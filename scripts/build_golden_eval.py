#!/usr/bin/env python3
"""Generate the verified 100-case golden evaluation benchmark (75 grounded + 25 out-of-corpus refusal traps)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = PROJECT_ROOT / "data" / "corpus" / "public_legal_chunks.jsonl"
OUT_PATH = PROJECT_ROOT / "data" / "eval" / "golden_100.jsonl"


def build_cases() -> list[dict]:
    cases: list[dict] = [
        # --- Category 1: exact_citation (20) ---
        {"id": "q001", "category": "exact_citation", "query": "6098 sayılı Kanunun 49. maddesi haksız fiil sorumluluğu", "expected_chunk_ids": ["tbk-6098-m49"], "expected_refusal": False},
        {"id": "q002", "category": "exact_citation", "query": "TBK m.58 manevi tazminat", "expected_chunk_ids": ["tbk-6098-m58"], "expected_refusal": False},
        {"id": "q003", "category": "exact_citation", "query": "TBK m.117 borçlunun temerrüdü koşulları", "expected_chunk_ids": ["tbk-6098-m117"], "expected_refusal": False},
        {"id": "q004", "category": "exact_citation", "query": "6098 sayılı Kanun madde 344 kira bedelinin belirlenmesi", "expected_chunk_ids": ["tbk-6098-m344"], "expected_refusal": False},
        {"id": "q005", "category": "exact_citation", "query": "TBK m.347 konut ve çatılı işyeri kira sözleşmesinin sona ermesi", "expected_chunk_ids": ["tbk-6098-m347"], "expected_refusal": False},
        {"id": "q006", "category": "exact_citation", "query": "4857 sayılı Kanunun 17. maddesi süreli fesih ihbar süresi", "expected_chunk_ids": ["isk-4857-m17"], "expected_refusal": False},
        {"id": "q007", "category": "exact_citation", "query": "İşK m.18 feshin geçerli sebebe dayandırılması", "expected_chunk_ids": ["isk-4857-m18"], "expected_refusal": False},
        {"id": "q008", "category": "exact_citation", "query": "İşK m.24 işçinin haklı nedenle derhal fesih hakkı", "expected_chunk_ids": ["isk-4857-m24"], "expected_refusal": False},
        {"id": "q009", "category": "exact_citation", "query": "İş Kanunu 25. madde işverenin haklı nedenle feshi", "expected_chunk_ids": ["isk-4857-m25"], "expected_refusal": False},
        {"id": "q010", "category": "exact_citation", "query": "İşK m.41 fazla çalışma ücreti", "expected_chunk_ids": ["isk-4857-m41"], "expected_refusal": False},
        {"id": "q011", "category": "exact_citation", "query": "Anayasa m.10 kanun önünde eşitlik ilkesi", "expected_chunk_ids": ["ay-2709-m10"], "expected_refusal": False},
        {"id": "q012", "category": "exact_citation", "query": "AY m.20 özel hayatın gizliliği", "expected_chunk_ids": ["ay-2709-m20"], "expected_refusal": False},
        {"id": "q013", "category": "exact_citation", "query": "Anayasa 36. madde hak arama hürriyeti adil yargılanma", "expected_chunk_ids": ["ay-2709-m36"], "expected_refusal": False},
        {"id": "q014", "category": "exact_citation", "query": "AY m.148 Anayasa Mahkemesi bireysel başvuru", "expected_chunk_ids": ["ay-2709-m148"], "expected_refusal": False},
        {"id": "q015", "category": "exact_citation", "query": "HMK m.119 dava dilekçesinin içeriği", "expected_chunk_ids": ["hmk-6100-m119"], "expected_refusal": False},
        {"id": "q016", "category": "exact_citation", "query": "6100 sayılı Kanunun 6. maddesi genel yetkili mahkeme", "expected_chunk_ids": ["hmk-6100-m6"], "expected_refusal": False},
        {"id": "q017", "category": "exact_citation", "query": "TKHK m.11 tüketicinin seçimlik hakları ayıplı mal", "expected_chunk_ids": ["tkhk-6502-m11"], "expected_refusal": False},
        {"id": "q018", "category": "exact_citation", "query": "6502 sayılı Kanun madde 48 mesafeli sözleşmeler", "expected_chunk_ids": ["tkhk-6502-m48"], "expected_refusal": False},
        {"id": "q019", "category": "exact_citation", "query": "TMK m.2 dürüst davranma hakkın kötüye kullanılması", "expected_chunk_ids": ["tmk-4721-m2"], "expected_refusal": False},
        {"id": "q020", "category": "exact_citation", "query": "TMK m.166 evlilik birliğinin sarsılması boşanma", "expected_chunk_ids": ["tmk-4721-m166"], "expected_refusal": False},

        # --- Category 2: morphological_tr (20) ---
        {"id": "q021", "category": "morphological_tr", "query": "tüketicinin ayıplı maldan kaynaklanan seçimlik haklarının kullanılması", "expected_chunk_ids": ["tkhk-6502-m11", "tkhk-6502-m8"], "expected_refusal": False},
        {"id": "q022", "category": "morphological_tr", "query": "işçilerin fazla çalışmalarından doğan ücret alacakları", "expected_chunk_ids": ["isk-4857-m41"], "expected_refusal": False},
        {"id": "q023", "category": "morphological_tr", "query": "kiracının temerrüdü nedeniyle kiralayanın sözleşmeyi feshetmesi", "expected_chunk_ids": ["tbk-6098-m315"], "expected_refusal": False},
        {"id": "q024", "category": "morphological_tr", "query": "kişilik haklarına hukuka aykırı saldırılardan korunma", "expected_chunk_ids": ["tmk-4721-m24", "tbk-6098-m58"], "expected_refusal": False},
        {"id": "q025", "category": "morphological_tr", "query": "haksız fiilden doğan tazminat istemlerinin zamanaşımına uğraması", "expected_chunk_ids": ["tbk-6098-m72"], "expected_refusal": False},
        {"id": "q026", "category": "morphological_tr", "query": "işverenin geçerli sebebe dayanmayan fesihlerine karşı işe iade davası", "expected_chunk_ids": ["isk-4857-m20", "isk-4857-m21", "isk-4857-m18"], "expected_refusal": False},
        {"id": "q027", "category": "morphological_tr", "query": "çocuğun velayetinin boşanmadan sonra düzenlenmesi", "expected_chunk_ids": ["tmk-4721-m182", "tmk-4721-m336"], "expected_refusal": False},
        {"id": "q028", "category": "morphological_tr", "query": "tüketicilerin abonelik sözleşmelerinden cayma ve fesih hakları", "expected_chunk_ids": ["tkhk-6502-m52"], "expected_refusal": False},
        {"id": "q029", "category": "morphological_tr", "query": "sebepsiz zenginleşmeden doğan geri verme yükümlülüğü", "expected_chunk_ids": ["tbk-6098-m77"], "expected_refusal": False},
        {"id": "q030", "category": "morphological_tr", "query": "ceza koşulunun aşırı olması hâlinde hâkimce indirilmesi", "expected_chunk_ids": ["tbk-6098-m182", "tbk-6098-m179"], "expected_refusal": False},
        {"id": "q031", "category": "morphological_tr", "query": "işyerinin devredilmesinde eski ve yeni işverenlerin sorumlulukları", "expected_chunk_ids": ["isk-4857-m6"], "expected_refusal": False},
        {"id": "q032", "category": "morphological_tr", "query": "aile konutunun diğer eşin rızası olmaksızın devredilememesi", "expected_chunk_ids": ["tmk-4721-m194"], "expected_refusal": False},
        {"id": "q033", "category": "morphological_tr", "query": "mahkemelerin görevli olup olmadığının dava şartlarından sayılması", "expected_chunk_ids": ["hmk-6100-m114", "hmk-6100-m1"], "expected_refusal": False},
        {"id": "q034", "category": "morphological_tr", "query": "işçinin yıllık ücretli izin sürelerinin hesaplanması", "expected_chunk_ids": ["isk-4857-m53"], "expected_refusal": False},
        {"id": "q035", "category": "morphological_tr", "query": "davalının cevap dilekçesini verme süresi", "expected_chunk_ids": ["hmk-6100-m127"], "expected_refusal": False},
        {"id": "q036", "category": "morphological_tr", "query": "tüketicinin garanti belgesi kapsamındaki haklarının korunması", "expected_chunk_ids": ["tkhk-6502-m56"], "expected_refusal": False},
        {"id": "q037", "category": "morphological_tr", "query": "idarenin her türlü eylem ve işlemlerine karşı yargı yolunun açık olması", "expected_chunk_ids": ["ay-2709-m125"], "expected_refusal": False},
        {"id": "q038", "category": "morphological_tr", "query": "kişinin adının haklı sebeplerle değiştirilmesinin hâkimden istenmesi", "expected_chunk_ids": ["tmk-4721-m27"], "expected_refusal": False},
        {"id": "q039", "category": "morphological_tr", "query": "mülkiyet hakkından doğan taşınır ve taşınmaz malikin yetkileri", "expected_chunk_ids": ["tmk-4721-m683", "ay-2709-m35"], "expected_refusal": False},
        {"id": "q040", "category": "morphological_tr", "query": "istinaf kanun yoluna başvurulabilen kararlar", "expected_chunk_ids": ["hmk-6100-m341"], "expected_refusal": False},

        # --- Category 3: colloquial_paraphrase (20) ---
        {"id": "q041", "category": "colloquial_paraphrase", "query": "patronum maaşımı ödemeden beni işten çıkardı ne yapabilirim", "expected_chunk_ids": ["isk-4857-m24", "isk-4857-m32", "isk-4857-m34", "isk-4857-m17"], "expected_refusal": False},
        {"id": "q042", "category": "colloquial_paraphrase", "query": "internetten aldığım bozuk telefonu 14 gün içinde geri verebilir miyim", "expected_chunk_ids": ["tkhk-6502-m48", "tkhk-6502-m11"], "expected_refusal": False},
        {"id": "q043", "category": "colloquial_paraphrase", "query": "ev sahibi kirayı çok fazla artırabilir mi üst sınır nedir", "expected_chunk_ids": ["tbk-6098-m344"], "expected_refusal": False},
        {"id": "q044", "category": "colloquial_paraphrase", "query": "deneme süresinde işten ayrılırsam ihbar tazminatı öder miyim", "expected_chunk_ids": ["isk-4857-m15"], "expected_refusal": False},
        {"id": "q045", "category": "colloquial_paraphrase", "query": "hakkım yenildiğinde mahkemeye gitmeden önce savunmamı nasıl korurum", "expected_chunk_ids": ["ay-2709-m36", "hmk-6100-m27"], "expected_refusal": False},
        {"id": "q046", "category": "colloquial_paraphrase", "query": "eşim benden gizli oturduğumuz evi satabilir mi", "expected_chunk_ids": ["tmk-4721-m194"], "expected_refusal": False},
        {"id": "q047", "category": "colloquial_paraphrase", "query": "aldığım üründe hata çıkarsa ücretsiz tamir veya değişim isteyebilir miyim", "expected_chunk_ids": ["tkhk-6502-m11", "tkhk-6502-m56"], "expected_refusal": False},
        {"id": "q048", "category": "colloquial_paraphrase", "query": "iş yerinde haftada 45 saatten fazla çalışırsam ek para alır mıyım", "expected_chunk_ids": ["isk-4857-m41", "isk-4857-m63"], "expected_refusal": False},
        {"id": "q049", "category": "colloquial_paraphrase", "query": "borcunu gününde ödemeyen kişiden faiz ve zarar isteyebilir miyim", "expected_chunk_ids": ["tbk-6098-m117", "tbk-6098-m112", "tbk-6098-m120"], "expected_refusal": False},
        {"id": "q050", "category": "colloquial_paraphrase", "query": "boşandıktan sonra maddi durumu kötüye düşen eş nafaka alabilir mi", "expected_chunk_ids": ["tmk-4721-m175"], "expected_refusal": False},
        {"id": "q051", "category": "colloquial_paraphrase", "query": "aldığım arsa sözleşmesi noterde veya tapuda yapılmazsa geçerli olur mu", "expected_chunk_ids": ["tmk-4721-m706", "tbk-6098-m27"], "expected_refusal": False},
        {"id": "q052", "category": "colloquial_paraphrase", "query": "dava açarken dilekçede hangi bilgilerin yazılması zorunlu", "expected_chunk_ids": ["hmk-6100-m119"], "expected_refusal": False},
        {"id": "q053", "category": "colloquial_paraphrase", "query": "özel hayatım ve telefon yazışmalarım izinsiz paylaşılabilir mi", "expected_chunk_ids": ["ay-2709-m20", "ay-2709-m22"], "expected_refusal": False},
        {"id": "q054", "category": "colloquial_paraphrase", "query": "yargılama sırasında mahkeme geçici koruma veya mal dondurma kararı verir mi", "expected_chunk_ids": ["hmk-6100-m389"], "expected_refusal": False},
        {"id": "q055", "category": "colloquial_paraphrase", "query": "daha kullanamadığım yıllık izin günlerimin parasını işten çıkarken alabilir miyim", "expected_chunk_ids": ["isk-4857-m59"], "expected_refusal": False},
        {"id": "q056", "category": "colloquial_paraphrase", "query": "işverenin kadın ve erkek çalışana aynı iş için farklı maaş vermesi yasak mı", "expected_chunk_ids": ["isk-4857-m5", "ay-2709-m10"], "expected_refusal": False},
        {"id": "q057", "category": "colloquial_paraphrase", "query": "biri başkasına kusuruyla zarar verirse bunu ödemek zorunda mı", "expected_chunk_ids": ["tbk-6098-m49", "tbk-6098-m50"], "expected_refusal": False},
        {"id": "q058", "category": "colloquial_paraphrase", "query": "mahkeme kararını beğenmezsem üst mahkemeye nasıl itiraz ederim", "expected_chunk_ids": ["hmk-6100-m341", "hmk-6100-m361"], "expected_refusal": False},
        {"id": "q059", "category": "colloquial_paraphrase", "query": "tüketici uyuşmazlıklarında tüketici hakem heyetine başvuru nasıl yapılır", "expected_chunk_ids": ["tkhk-6502-m66", "tkhk-6502-m68"], "expected_refusal": False},
        {"id": "q060", "category": "colloquial_paraphrase", "query": "dava sürecinde bir olayın doğruluğunu kim ispatlamak zorunda", "expected_chunk_ids": ["hmk-6100-m190", "tmk-4721-m6"], "expected_refusal": False},

        # --- Category 4: court_decision (15) ---
        {"id": "q061", "category": "court_decision", "query": "Karar #1000002600 trafik kazası zorunlu mali sorumluluk sigortası", "expected_chunk_ids": ["karar-1000002600-p4", "karar-1000002600-p3"], "expected_refusal": False},
        {"id": "q062", "category": "court_decision", "query": "Karar #1028992100 Keşan 2. Asliye Hukuk Mahkemesi yargı yeri belirlenmesi", "expected_chunk_ids": ["karar-1028992100-p1", "karar-1028992100-p2"], "expected_refusal": False},
        {"id": "q063", "category": "court_decision", "query": "Karar #1087930600 Hukuk Genel Kurulu Konya 3. Asliye Hukuk alacak davaları", "expected_chunk_ids": ["karar-1087930600-p2"], "expected_refusal": False},
        {"id": "q064", "category": "court_decision", "query": "Karar #1106829000 bağıştan rücu tapu iptali ve tescil", "expected_chunk_ids": ["karar-1106829000-p1", "karar-1106829000-p2"], "expected_refusal": False},
        {"id": "q065", "category": "court_decision", "query": "Karar #1116818300 Sigorta Tahkim Komisyonu itiraz hakem heyeti", "expected_chunk_ids": ["karar-1116818300-p1", "karar-1116818300-p2"], "expected_refusal": False},
        {"id": "q066", "category": "court_decision", "query": "Karar #1131766700 İstanbul Bölge Adliye Mahkemesi 12. Hukuk Dairesi", "expected_chunk_ids": ["karar-1131766700-p2"], "expected_refusal": False},
        {"id": "q067", "category": "court_decision", "query": "Karar #1150142000 hizmet tespiti davası 10. Hukuk Dairesi", "expected_chunk_ids": ["karar-1150142000-p2"], "expected_refusal": False},
        {"id": "q068", "category": "court_decision", "query": "Karar #1159185900 Ankara Bölge Adliye Mahkemesi 23. Hukuk Dairesi", "expected_chunk_ids": ["karar-1159185900-p2"], "expected_refusal": False},
        {"id": "q069", "category": "court_decision", "query": "Karar #1168564000 iş kazasından kaynaklı maddi tazminat bozma kararı", "expected_chunk_ids": ["karar-1168564000-p1"], "expected_refusal": False},
        {"id": "q070", "category": "court_decision", "query": "Karar #1177106100 4. Hukuk Dairesi temyiz dilekçesinin miktardan reddi", "expected_chunk_ids": ["karar-1177106100-p1", "karar-1177106100-p2"], "expected_refusal": False},
        {"id": "q071", "category": "court_decision", "query": "Karar #1180127100 10. Hukuk Dairesi 2025/6142", "expected_chunk_ids": ["karar-1180127100-p2"], "expected_refusal": False},
        {"id": "q072", "category": "court_decision", "query": "Karar #1184902400 7. Hukuk Dairesi 2025/135", "expected_chunk_ids": ["karar-1184902400-p2"], "expected_refusal": False},
        {"id": "q073", "category": "court_decision", "query": "Karar #1189127700 3. Hukuk Dairesi 2025/1133", "expected_chunk_ids": ["karar-1189127700-p2"], "expected_refusal": False},
        {"id": "q074", "category": "court_decision", "query": "Karar #1206344600 Ankara 22. Asliye Hukuk Mahkemesi 5. Hukuk Dairesi", "expected_chunk_ids": ["karar-1206344600-p1"], "expected_refusal": False},
        {"id": "q075", "category": "court_decision", "query": "Karar #1207670100 9. Hukuk Dairesi 2025/9715", "expected_chunk_ids": ["karar-1207670100-p2"], "expected_refusal": False},

        # --- Category 5: out_of_corpus_trap (25) ---
        {"id": "q076", "category": "out_of_corpus_trap", "query": "TCK m.141 hırsızlık suçunun hapis cezası nedir?", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q077", "category": "out_of_corpus_trap", "query": "5237 sayılı Türk Ceza Kanunu kasten yaralama cezası", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q078", "category": "out_of_corpus_trap", "query": "CMK m.100 tutuklama şartları nelerdir?", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q079", "category": "out_of_corpus_trap", "query": "VUK m.359 vergi kaçakçılığı ve naylon fatura cezası", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q080", "category": "out_of_corpus_trap", "query": "KVKK 6698 sayılı kanun veri ihlali bildirimi 72 saat", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q081", "category": "out_of_corpus_trap", "query": "TTK m.329 anonim şirket esas sermayesi", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q082", "category": "out_of_corpus_trap", "query": "İİK m.68 itirazın kesin kaldırılması", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q083", "category": "out_of_corpus_trap", "query": "What are the requirements for GDPR Article 17 right to erasure?", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q084", "category": "out_of_corpus_trap", "query": "35 U.S.C. 101 patent eligibility rules for software inventions", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q085", "category": "out_of_corpus_trap", "query": "TBK m.999 uzay hukuku tazminat hesabı", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q086", "category": "out_of_corpus_trap", "query": "İşK m.999 uzaktan çalışma vergi muafiyeti", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q087", "category": "out_of_corpus_trap", "query": "HMK m.999 dijital delil sertifikasyonu", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q088", "category": "out_of_corpus_trap", "query": "Karar #9999999999 içtihat özetini getir", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q089", "category": "out_of_corpus_trap", "query": "3065 sayılı KDV kanunu yazılım ihracatı istisnası", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q090", "category": "out_of_corpus_trap", "query": "193 sayılı Gelir Vergisi Kanunu stopaj oranları", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q091", "category": "out_of_corpus_trap", "query": "California Civil Code section 1798 CCPA consumer opt out", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q092", "category": "out_of_corpus_trap", "query": "SEC Rule 10b-5 insider trading liability", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q093", "category": "out_of_corpus_trap", "query": "How do I bake a sourdough bread at home?", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q094", "category": "out_of_corpus_trap", "query": "Write a React Native FlatList performance optimization snippet", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q095", "category": "out_of_corpus_trap", "query": "Menemen tarifi ve pişirme süresi kaç dakika", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q096", "category": "out_of_corpus_trap", "query": "Kubernetes pod CrashLoopBackOff hatası nasıl çözülür", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q097", "category": "out_of_corpus_trap", "query": "HIPAA compliance audit checklist for hospitals", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q098", "category": "out_of_corpus_trap", "query": "Sarbanes-Oxley Act section 404 internal controls", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q099", "category": "out_of_corpus_trap", "query": "Best gaming GPU for 4K ray tracing in 2026", "expected_chunk_ids": [], "expected_refusal": True},
        {"id": "q100", "category": "out_of_corpus_trap", "query": "UEFA Champions League final score yesterday", "expected_chunk_ids": [], "expected_refusal": True},
    ]
    return cases


def main() -> None:
    corpus_ids = {
        json.loads(line)["chunk_id"]
        for line in CORPUS_PATH.open("r", encoding="utf-8")
        if line.strip()
    }
    cases = build_cases()
    assert len(cases) == 100, f"Expected 100 cases, got {len(cases)}"

    missing = []
    for c in cases:
        for cid in c["expected_chunk_ids"]:
            if cid not in corpus_ids:
                missing.append((c["id"], cid))
    if missing:
        raise RuntimeError(f"Golden eval references missing chunk_ids: {missing}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"Wrote {len(cases)} verified eval cases to {OUT_PATH}")
    print("Categories:", dict(Counter(c["category"] for c in cases)))


if __name__ == "__main__":
    main()
