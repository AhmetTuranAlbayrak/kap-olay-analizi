"""
Anlasma zincirleri (Adim 5)

Ayni anlasmaya ait KAP bildirimlerini birbirine baglar, her bildirimin asamasini
metinden belirler ve her zincirin sonucunu (tamamlandi / iptal / acik / belirsiz) cikarir.

Baglama yontemleri (guven sirasina gore):
  ref      : Bildirimdeki "Konuya Iliskin Daha Once Yapilan Aciklamanin Tarihi" alanindaki
             tarih(ler)de ayni hissenin yayinladigi bildirim. O gun birden fazla bildirim varsa
             konu (Ozet Bilgi) benzerligi, ayni bildirim tipi ve ayni olay turu ile en uygunu secilir.
  karsi    : Ayni hisse, ayni normalize karsi taraf, 540 gun icinde. Sadece birlesme/satin alma,
             varlik alim-satimi ve pay devri icin (sozlesme/ihale icin degil: ayni musteriyle ayri
             sozlesmeler ayri anlasmadir).

Asama (metinden, oncelik sirasiyla):
  iptal > tamamlandi > onaylandi > imza > onay_bekliyor > gorusme > soylenti_yaniti > olagan_disi_hareket > diger

Kullanim:
    python build_chains.py
"""
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("cikti_zincir")
OUT.mkdir(exist_ok=True)

DEAL_EVENT_TYPES = {"merger_acquisition", "asset_sale", "asset_acquisition", "share_transfer",
                    "new_contract", "tender_result", "contract_termination", "regulatory_approval"}
DEAL_KAP_TYPES = ("Finansal Duran Varlık", "Maddi Duran Varlık", "Birleşme", "Bölünme", "Yeni İş İlişkisi",
                  "Haber ve Söylentilere", "Olağan Dışı Fiyat", "Pay Devri", "İhale", "Ortak Girişim",
                  "Devralma", "Pay Alım Teklifi")
# Anlasma olmayan, ama GPT'nin bazen anlasma turu sandigi ya da birbirine rutin
# referans veren bildirimler: zincirlere hic alinmaz.
EXCLUDE_KAP = ("Pay Alım Satım Bildirimi", "Kredi Derecelendirmesi", "Değerleme Raporu", "İhraç Belgesi",
               "Borçlanma Araç", "Kurumsal Yönetim", "Finansal Rapor", "Faaliyet Raporu", "Sermaye Artırımından Elde",
               "Likidite Sağlayıcı", "Hak Kullanımı", "Kar Payı", "Genel Kurul", "Payların Geri Alınması",
               "Sürdürülebilirlik", "Halka Arz", "Tertip İhraç", "Sorumluluk Beyanı", "Geleceğe Dönük",
               "Katılım Finansı", "Kayıtlı Sermaye", "Esas Sözleşme", "Yönetim Kurulu Komite",
               "Transfer Görüşmeleri", "Faaliyetlerin Kısmen", "Yetki ve İzin Belgeleri")
EXCLUDE_SUBJ = re.compile(r"geri al[ıi]m|pay al[ıi]m sat[ıi]m|eurobond|tahvil|bono|sukuk|kira sertifika|borçlanma arac|"
                          r"kredi derecelendirme|sendikasyon|kupon|itfa|pay alım işlemleri hakkında", re.I)
PROCESS_TYPES = {"merger_acquisition", "asset_sale", "asset_acquisition", "share_transfer", "tender_result"}

# Sadece gerceklesmis (gecmis zaman) ifadeler. "-acak/-ebilecek/-mesi halinde" gibi kosul ve
# gelecek ifadeleri ile KAP form etiketleri (or. "Islemin Tamamlandigi/Tamamlanacagi Tarih") eslesmez.
PAST = r"(?:mış|miş|muş|müş|dı|di|du|dü|tı|ti)(?:tır|tir|tur|tür)?\b"
STAGE_RULES = [
    ("iptal", r"görüşmeler(?:e|in)? (?:son verilmi|sonlandırılmı|sona erdirilmi|sona ermi)|"
              r"vazgeçil" + PAST + r"|vazgeçilmesine karar|iptal edil" + PAST + r"|feshedil" + PAST + r"|"
              r"gerçekleşmeyecek(?:tir)?\b|gerçekleşmemi" + PAST + r"|olumsuz sonuçlan" + PAST + r"|"
              r"izin verilme" + PAST + r"|onay verilme" + PAST + r"|reddedil" + PAST + r"|"
              r"anlaşma(?:ya)? varılama" + PAST + r"|devam edilmemesine karar|sona erdirilmesine karar"),
    ("tamamlandi", r"(?:devir|devr\w*|satış\w*|alım\w*|edinim\w*|birleşme\w*|işlem\w*|kapanış\w*|transfer\w*|tescil\w*)"
                   r" (?:[\wçğıöşü.,]+ ){0,4}(?:tamamlan|gerçekleştiril|sonuçlandırıl)" + PAST + r"|"
                   r"münfesih|tescil edil" + PAST + r"|pay devri gerçekleş" + PAST + r"|tapu devri (?:yapıl|gerçekleş)" + PAST),
    ("onaylandi", r"(?:rekabet kurul\w*|spk|sermaye piyasası kurulu|bddk|epdk|kurul\w*)[^.]{0,80}?(?:izin veril|onaylan|uygun görül|onay veril)" + PAST + r"|"
                  r"ihale(?:si)? (?:üzerimizde )?kesinleş" + PAST + r"|kesinleşmi" + PAST),
    ("imza", r"imzalan" + PAST + r"|sözleşme(?:si)? imzala" + PAST + r"|anlaşma(?:ya)? varıl" + PAST + r"|anlaşma sağlan" + PAST),
    ("onay_bekliyor", r"(?:rekabet kurum\w*|spk|bddk|epdk|kurul\w*)[^.]{0,80}(?:başvuru(?:da bulunul|lmuş| yapıl)|onay\w* (?:alınması|bekl)|izn\w* (?:alınması|bekl))|"
                      r"onayına tabi|izne tabi|en yüksek teklif|ihale(?:ye)? teklif ver"),
    ("gorusme", r"görüşme|müzakere|niyet mektubu|mutabakat zaptı|ön protokol|ön anlaşma|değerlendirme aşamasında|"
                r"due diligence|durum tespit|teklif (?:alın|veril|sun)|bağlayıcı olmayan|fizibilite"),
]
STAGE_ORDER = {"soylenti_yaniti": 0, "olagan_disi_hareket": 0, "diger": 1, "gorusme": 2, "onay_bekliyor": 3,
               "imza": 4, "onaylandi": 5, "tamamlandi": 6, "iptal": 6}
COMPILED = [(s, re.compile(p, re.IGNORECASE)) for s, p in STAGE_RULES]
GPT_STATUS = [("iptal", r"^\W*(?:iptal edil(?:di|miştir|mi[şs])|sonlandırıldı|feshedildi|vazgeçildi)"),
              ("tamamlandi", r"^\W*(?:tamamlandı|tamamlanmıştır|tamamlanmış\b)"),
              ("onaylandi", r"^\W*onaylandı"),
              ("onay_bekliyor", r"^\W*(?:onay bekl|kesinleşmedi|bekleniyor)")]


def tr_lower(s):
    s = s if isinstance(s, str) else ""
    return unicodedata.normalize("NFC", s.replace("I", "ı").replace("İ", "i").lower())


FORM_LABELS = re.compile(r"işlemin tamamlandığı/tamamlanacağı tarih|date on which the transaction was/will[^|]*", re.I)


def stage_of(text, dtype, gpt_status):
    t = FORM_LABELS.sub(" ", tr_lower(text))
    for s, rx in COMPILED:
        if rx.search(t):
            return s
    g = tr_lower(gpt_status) if isinstance(gpt_status, str) else ""
    for s, p in GPT_STATUS:
        if re.search(p, g):
            return s
    if "Haber ve Söylentilere" in dtype:
        return "soylenti_yaniti"
    if "Olağan Dışı Fiyat" in dtype:
        return "olagan_disi_hareket"
    return "diger"


STOP = {"a.ş.", "aş", "a.s.", "ve", "ile", "hk.", "hk", "hakkında", "ilişkin", "bildirim", "açıklama", "şirketimiz",
        "san.", "tic.", "sanayi", "ticaret", "anonim", "şirketi", "ltd.", "şti.", "the", "of", "inc.", "s.a.", "gmbh"}


GENERIC = {"spk", "özel", "durum", "durumlar", "açıklaması", "açıklamas", "genel", "tebliği", "tebliğinin", "tebliğ", "maddesinin",
           "maddesi", "fıkrası", "fıkra", "çerçevesinde", "kapsamında", "yapılan", "uyarınca", "güncelleme", "düzeltme",
           "şirketimizin", "şirketimiz", "bağlı", "ortaklığı", "ortaklığımız", "iştirakimiz", "grup", "şirketlerimizden",
           "ihale", "ihalesi", "ihalesine", "ihaleye", "sonucu", "sonuçları", "süreci", "sözleşme", "sözleşmesi", "imzalanması",
           "imzalanan", "satış", "satışı", "satışına", "alım", "alımı", "alımına", "hisse", "hissesi", "hisselerinin", "pay", "payları",
           "paylarının", "payının", "satın", "alınması", "alınmasına", "birleşme", "birleşmesi", "devir", "devri", "devralınması",
           "proje", "projesi", "işi", "karşılığı", "gelir", "paylaşımı", "arsa", "anahtar", "teslim", "ilan", "ilanı", "teklif",
           "teklifi", "yeni", "iş", "ilişkisi", "anlaşması", "anlaşma", "hakk", "tarihli", "açıklamamız", "açıklamamıza", "edinimi",
           "finansal", "duran", "varlık", "varlıkların", "maddi", "memorandum", "understanding", "mutabakat", "metni", "tamamlanması",
           "kurulması", "işlemleri", "işlemi", "işlemine", "sayılı", "ii", "md", "hk", "toplantısı", "olunan"}


def tokens(s):
    return {w for w in re.findall(r"[\wçğıöşü]+", tr_lower(s)) if len(w) > 2 and w not in STOP and not w.isdigit()}


def dtokens(s):
    """Ayirt edici kelimeler: kalip ifadeler ve genel anlasma kelimeleri cikarilmis."""
    return {w for w in tokens(s) if w not in GENERIC}


def norm_cp(s):
    if not isinstance(s, str) or not s.strip():
        return None
    tk = [w for w in re.findall(r"[\wçğıöşü]+", tr_lower(s)) if w not in STOP and len(w) > 1]
    return " ".join(tk[:3]) if tk else None


class DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    e = pd.read_csv("cikti_tum/events.csv", low_memory=False, parse_dates=["published_at"], dtype={"kap_id": str})
    tx = pd.read_pickle("cikti_tum/texts.pkl")
    tx["kap_id"] = tx["kap_id"].astype(str)
    e = e.merge(tx, on="kap_id", how="left")
    e["d"] = e["published_at"].dt.normalize()
    e["subj_tok"] = e["subject"].map(tokens)
    e["cp_norm"] = e["counterparty"].map(norm_cp)
    dt = e["disclosure_type"].fillna("")
    e["eligible"] = ((e["event_type"].isin(DEAL_EVENT_TYPES) | dt.str.contains("|".join(map(re.escape, DEAL_KAP_TYPES))))
                     & ~dt.str.contains("|".join(map(re.escape, EXCLUDE_KAP)))
                     & ~e["subject"].fillna("").str.contains(EXCLUDE_SUBJ)
                     & ~e["text"].fillna("").str.contains(r"futbolcu|teknik direktör|basketbolcu|oyuncu(?:muz|nun)", case=False))
    elig = set(e.loc[e["eligible"], "kap_id"])
    e = e[e["eligible"]].copy()
    by_day = e.groupby(["ticker", "d"]).groups
    row = e.set_index("kap_id")

    # Konu basligi da metne eklenir (or. "...Islemin Tamamlanmasina Iliskin")
    subj_done = e["subject"].fillna("").str.contains(r"tamamlanmas[ıi]na ili[şs]kin|tamamlanmas[ıi] hk|tamamlanmas[ıi] hakk[ıi]nda|tamamland", case=False)
    e["stage"] = [("tamamlandi" if sd else stage_of(t, dt or "", st))
                  for t, dt, st, sd in zip(e["text"].fillna(""), e["disclosure_type"].fillna(""), e["status"], subj_done)]
    # iptal, konu basligindan da
    subj_cancel = e["subject"].fillna("").str.contains(r"iptal|vazge[çc]|sona erdiril|sonland[ıi]r", case=False)
    e.loc[subj_cancel & (e["stage"] != "tamamlandi"), "stage"] = "iptal"
    dsu = DSU()
    edges = []
    cand_edges = []
    mind = e["d"].min()
    # 1) Acik referanslar
    for r in e[e["n_prev_ref_dates"] > 0].itertuples():
        for ds in str(r.prev_ref_dates).split(";"):
            d = pd.to_datetime(ds, format="%d.%m.%Y", errors="coerce")
            if pd.isna(d) or d < mind or d >= r.d:
                continue
            cand = by_day.get((r.ticker, d))
            if cand is None or len(cand) == 0:
                continue
            best, best_s = None, -1
            for ci in cand:
                c = e.loc[ci]
                s = 3 * len(r.subj_tok & c.subj_tok) / max(1, len(r.subj_tok | c.subj_tok))
                s += 1.0 * (c.disclosure_type == r.disclosure_type) + 0.7 * (c.event_type == r.event_type)
                s += 1.0 * (bool(r.cp_norm) and r.cp_norm == c.cp_norm)
                s += 0.5 * (c.event_type in DEAL_EVENT_TYPES)
                if s > best_s:
                    best, best_s = c.kap_id, s
            cand_edges.append((r.published_at, r.kap_id, best, "ref", round(best_s, 2), len(cand)))

    # 2) Karsi taraf (sadece surec tipi anlasmalar)
    pt = e[e["event_type"].isin(PROCESS_TYPES - {"tender_result"}) & e["cp_norm"].notna()].sort_values("published_at")
    for (tk, cp), g in pt.groupby(["ticker", "cp_norm"]):
        g = g.sort_values("published_at")
        prev = None
        for r in g.itertuples():
            if prev is not None and (r.published_at - prev.published_at).days <= 540:
                cand_edges.append((r.published_at, r.kap_id, prev.kap_id, "karsi", 1.0, 1))
            prev = r
    # 3) Konu benzerligi: ayni hisse, 540 gun icinde, en az 2 ayirt edici ortak kelime ve Jaccard >= 0,5
    e["dtok"] = e["subject"].map(dtokens)
    for tk, g in e[e["dtok"].map(len) >= 2].sort_values("published_at").groupby("ticker"):
        recs = list(g[["kap_id", "published_at", "dtok"]].itertuples(index=False))
        for i, (k, t, tok) in enumerate(recs):
            best, best_j = None, 0.0
            for k2, t2, tok2 in recs[max(0, i - 400):i]:
                if (t - t2).days > 540 or (t - t2).days < 0:
                    continue
                inter = len(tok & tok2)
                if inter < 2:
                    continue
                j = inter / len(tok | tok2)
                if j >= 0.5 and j > best_j:
                    best, best_j = k2, j
            if best is not None:
                cand_edges.append((t, k, best, "konu", round(best_j, 2), 1))

    # Birlestirme: kenarlar yeni bildirimin zamanina gore islenir. Bagli olunacak zincir daha once
    # tamamlanmis/iptal olmussa ve yeni bildirim bir baslangic asamasindaysa (ihale, teklif, gorusme...)
    # bu yeni bir anlasmadir: baglanmaz (or. ayni basliklarla tekrar eden portfoy satislari).
    START_STAGES = {"gorusme", "onay_bekliyor", "soylenti_yaniti", "olagan_disi_hareket", "diger", "imza"}
    stage_of_id = dict(zip(e["kap_id"], e["stage"]))
    time_of_id = dict(zip(e["kap_id"], e["published_at"]))
    term_times = defaultdict(list)
    seen_term = set()
    pri = {"ref": 0, "karsi": 1, "konu": 2}
    for t, k, k2, meth, sc, nc in sorted(cand_edges, key=lambda x: (x[0], pri[x[3]])):
        # bu zamana kadar gerceklesmis terminal bildirimleri kaydet
        r2 = dsu.find(k2)
        if stage_of_id[k] in START_STAGES and any(tt < t for tt in term_times.get(r2, [])):
            continue
        r1 = dsu.find(k)
        if r1 != r2:
            merged = term_times.pop(r1, []) + term_times.pop(r2, [])
            dsu.union(k, k2)
            term_times[dsu.find(k)] = merged
        edges.append((k, k2, meth, sc, nc))
        for kk in (k, k2):
            if kk not in seen_term and stage_of_id[kk] in ("tamamlandi", "iptal"):
                seen_term.add(kk)
                term_times[dsu.find(kk)].append(time_of_id[kk])
    pd.DataFrame(edges, columns=["kap_id", "linked_to", "method", "score", "n_candidates"]).to_csv(OUT / "edges.csv", index=False)

    # Asamalar
    e["is_deal_related"] = True
    e["chain_id"] = [dsu.find(k) for k in e["kap_id"]]

    # Zincirler: anlasma ile ilgili en az bir bildirim iceren bilesenler
    ch = e[e.groupby("chain_id")["is_deal_related"].transform("any")].copy()
    ch = ch.sort_values(["chain_id", "published_at"])
    data_end = e["published_at"].max()

    def summarize(g):
        g = g.sort_values("published_at")
        types = g.loc[g["event_type"].isin(DEAL_EVENT_TYPES | {"other"}), "event_type"]
        main_type = types[types.isin(DEAL_EVENT_TYPES)].mode()
        main_type = main_type.iat[0] if len(main_type) else (g["event_type"].mode().iat[0])
        st = list(g["stage"])
        last_term = max([i for i, s in enumerate(st) if s == "iptal"], default=-1)
        last_done = max([i for i, s in enumerate(st) if s == "tamamlandi"], default=-1)
        if last_term > last_done:
            outcome = "iptal"
        elif last_done >= 0:
            outcome = "tamamlandi"
        else:
            outcome = "acik" if (data_end - g["published_at"].iat[-1]).days < 365 else "belirsiz"
        first_stage = st[0]
        return pd.Series({
            "ticker": g["ticker"].iat[0], "n_events": len(g), "main_type": main_type,
            "start": g["published_at"].iat[0], "end": g["published_at"].iat[-1],
            "days": (g["published_at"].iat[-1] - g["published_at"].iat[0]).days,
            "first_stage": first_stage, "max_stage": max(st, key=lambda s: STAGE_ORDER[s]),
            "stages": " > ".join(st), "outcome": outcome,
            "has_rumor": any(s in ("soylenti_yaniti", "olagan_disi_hareket") for s in st),
            "first_kap_id": g["kap_id"].iat[0],
            "outcome_kap_id": g["kap_id"].iat[max(last_term, last_done)] if max(last_term, last_done) >= 0 else None,
            "counterparty": g["counterparty"].dropna().iat[0] if g["counterparty"].notna().any() else None,
            "subject": g["subject"].dropna().iat[0] if g["subject"].notna().any() else None,
        })

    chains = ch.groupby("chain_id").apply(summarize, include_groups=False).reset_index()
    chains.to_csv(OUT / "chains.csv", index=False, encoding="utf-8-sig")
    ch[["chain_id", "kap_id", "ticker", "published_at", "disclosure_type", "event_type", "subject", "counterparty",
        "status", "stage", "kap_url"]].to_csv(OUT / "chain_events.csv", index=False, encoding="utf-8-sig")
    e[["kap_id", "stage", "is_deal_related", "chain_id"]].to_csv(OUT / "event_stage.csv", index=False)

    multi = chains[chains["n_events"] >= 2]
    print(f"kenar: {len(edges)} | anlasma iceren bilesen: {len(chains)} | 2+ bildirimli zincir: {len(multi)}")
    print("asama dagilimi (anlasma ile ilgili):", e[e.is_deal_related].stage.value_counts().to_dict())
    print("sonuc (2+):", multi.outcome.value_counts().to_dict())
    print("ana tur (2+):", multi.main_type.value_counts().to_dict())
    print("zincir boyu:", multi.n_events.describe().round(1).to_dict())


if __name__ == "__main__":
    main()
