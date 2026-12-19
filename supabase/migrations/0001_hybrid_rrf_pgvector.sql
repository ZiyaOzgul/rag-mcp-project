-- Production Supabase pgvector + Turkish Full-Text Search (tsvector) Hybrid RRF Migration
-- Matches the 384-dim dense embeddings produced by sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

create extension if not exists vector;

create table if not exists public.legal_chunks (
  chunk_id     text primary key,
  source_type  text not null check (source_type in ('statute', 'decision')),
  law_code     text not null,
  law_abbrev   text not null,
  article_no   text not null default '',
  decision_id  text not null default '',
  citation     text not null,
  title        text not null,
  content      text not null,
  embedding    vector(384) not null,
  fts          tsvector generated always as (
    setweight(to_tsvector('turkish', coalesce(citation, '')), 'A') ||
    setweight(to_tsvector('turkish', coalesce(title, '')), 'B') ||
    setweight(to_tsvector('turkish', coalesce(content, '')), 'C')
  ) stored,
  created_at   timestamptz not null default now()
);

-- Fast approximate nearest neighbor index for cosine distance
create index if not exists legal_chunks_embedding_hnsw_idx
  on public.legal_chunks
  using hnsw (embedding vector_cosine_ops)
  with (m = 16, ef_construction = 64);

-- Fast Turkish full-text GIN index for lexical BM25-style ranking
create index if not exists legal_chunks_fts_gin_idx
  on public.legal_chunks
  using gin (fts);

create index if not exists legal_chunks_law_code_idx
  on public.legal_chunks (law_code);

-- Read-only public corpus policy (public Turkish statutes & court decisions)
alter table public.legal_chunks enable row level security;

drop policy if exists "public_read_legal_chunks" on public.legal_chunks;
create policy "public_read_legal_chunks"
  on public.legal_chunks
  for select
  using (true);

-- Hybrid Reciprocal Rank Fusion (RRF) RPC combining pgvector cosine + Turkish FTS
create or replace function public.match_legal_chunks_hybrid_rrf(
  query_text       text,
  query_embedding  vector(384),
  match_count      int default 10,
  rrf_k            int default 60,
  filter_law_code  text default null,
  candidate_pool   int default 40
)
returns table (
  chunk_id     text,
  source_type  text,
  law_code     text,
  law_abbrev   text,
  article_no   text,
  decision_id  text,
  citation     text,
  title        text,
  content      text,
  vector_sim   float8,
  fts_rank     float8,
  rrf_score    float8
)
language sql
stable
as $$
  with vector_hits as (
    select
      c.chunk_id,
      (1.0 - (c.embedding <=> query_embedding))::float8 as vector_sim,
      row_number() over (order by c.embedding <=> query_embedding) as v_rank
    from public.legal_chunks c
    where filter_law_code is null or c.law_code = filter_law_code
    order by c.embedding <=> query_embedding
    limit candidate_pool
  ),
  lexical_hits as (
    select
      c.chunk_id,
      ts_rank_cd(c.fts, plainto_tsquery('turkish', query_text))::float8 as fts_rank,
      row_number() over (order by ts_rank_cd(c.fts, plainto_tsquery('turkish', query_text)) desc) as l_rank
    from public.legal_chunks c
    where (filter_law_code is null or c.law_code = filter_law_code)
      and c.fts @@ plainto_tsquery('turkish', query_text)
    order by fts_rank desc
    limit candidate_pool
  ),
  fused as (
    select
      coalesce(v.chunk_id, l.chunk_id) as chunk_id,
      coalesce(v.vector_sim, 0.0)::float8 as vector_sim,
      coalesce(l.fts_rank, 0.0)::float8 as fts_rank,
      (
        coalesce(1.0 / (rrf_k + v.v_rank), 0.0) +
        coalesce(1.0 / (rrf_k + l.l_rank), 0.0)
      )::float8 as rrf_score
    from vector_hits v
    full outer join lexical_hits l on v.chunk_id = l.chunk_id
  )
  select
    c.chunk_id,
    c.source_type,
    c.law_code,
    c.law_abbrev,
    c.article_no,
    c.decision_id,
    c.citation,
    c.title,
    c.content,
    f.vector_sim,
    f.fts_rank,
    f.rrf_score
  from fused f
  join public.legal_chunks c on c.chunk_id = f.chunk_id
  order by f.rrf_score desc
  limit match_count;
$$;
