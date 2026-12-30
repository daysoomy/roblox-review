"""Reproduksi model B k_global=6, k_sub=2 dari dokumen hasil revisi yang tersimpan.
Jalankan dari folder proyek. Gagal jika assignment hasil fit tidak identik dengan notebook.
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import Normalizer
from threadpoolctl import threadpool_limits
import sys
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from final_model import NAMA, KODE, predict_clean

D = BASE / 'data'
M = BASE / 'model'
R1 = D / 'revisi_tanpa_filter_bahasa'
R2 = D / 'revisi_subclustering'
KEY = 'B_tanpa_filter_k6'
SEEDS = (42, 7, 13, 21, 99)

def fit_features(text):
    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
        min_df=2, max_df=.85, ngram_range=(1,2), sublinear_tf=True, smooth_idf=True, norm='l2')
    X = vec.fit_transform(text)
    valid = X.getnnz(axis=1) > 0
    svd = TruncatedSVD(n_components=min(100, X.shape[1]-1), random_state=42)
    Z = Normalizer(copy=False).fit_transform(svd.fit_transform(X[valid]))
    return vec, X, Z, valid, svd

def fit_km(Z, k):
    models = [KMeans(n_clusters=k, n_init=50, random_state=s).fit(Z) for s in SEEDS]
    ari = np.mean([adjusted_rand_score(a.labels_, b.labels_) for i,a in enumerate(models) for b in models[i+1:]])
    return min(models, key=lambda m:m.inertia_), float(ari)

def main():
    df = pd.read_csv(R1 / 'assignments_with_language.csv')
    saved = pd.read_csv(R2 / 'hierarchy_assignments_all.csv', dtype={'hierarchy_k2':str})
    saved = saved[saved.skenario == KEY].reset_index(drop=True)
    assert df['text_with_stemming'].equals(saved['text_with_stemming'])
    print('Fit TF-IDF + LSA + K-Means global', flush=True)
    with threadpool_limits(limits=2):
        vg, Xg, Zg, maskg, sg = fit_features(df.text_with_stemming)
        kg, ag = fit_km(Zg, 6)
        global_ids = np.full(len(df), -1, dtype=int)
        global_ids[maskg] = kg.labels_
        np.testing.assert_array_equal(global_ids, df.cluster_k6)
        parent = np.flatnonzero(global_ids == 5)
        print('Fit TF-IDF + LSA + K-Means lokal', flush=True)
        vl, Xl, Zl, maskl, sl = fit_features(df.iloc[parent].text_with_stemming)
        kl, al = fit_km(Zl, 2)
        final = global_ids.copy()
        final[parent] = -1
        final[parent[maskl]] = kl.labels_ + 5
        status = np.where(global_ids < 0, 'tanpa_fitur_global', np.where(final < 0, 'tanpa_fitur_lokal', 'teralokasi'))
        hierarchy = [KODE[c] if c>=0 else ('5.tidak_teralokasi' if g == 5 else 'tanpa_fitur_global')
                     for c,g in zip(final,global_ids)]
        np.testing.assert_array_equal(hierarchy, saved.hierarchy_k2)
        model = dict(vectorizer=vg, svd=sg, global_kmeans=kg, local_vectorizer=vl, local_svd=sl,
                     local_kmeans=kl, parent_cluster=5, k=7, k_global=6, k_sub=2,
                     algoritma='K-Means dua tahap', nama_cluster=NAMA, kode_cluster=KODE,
                     ari_global=ag, ari_lokal=al)
        pg,pf,ps = predict_clean(df.text_with_stemming, model)
        np.testing.assert_array_equal(pg,global_ids)
        np.testing.assert_array_equal(pf,final)
        np.testing.assert_array_equal(ps,status)
    df['cluster_global'] = global_ids
    df['cluster'] = final
    df['kode_cluster'] = hierarchy
    df['status'] = status
    df['nama_cluster'] = df.cluster.map(NAMA).fillna('Tidak teralokasi')
    valid_global_positions = np.flatnonzero(maskg)
    valid_local_positions = parent[maskl]
    rows, keywords, examples = [], {}, {}
    for c in NAMA:
        subset = df[df.cluster == c]
        vec, X, Z, positions, km, idx = ((vg,Xg,Zg,valid_global_positions,kg,c) if c<5
                                        else (vl,Xl,Zl,valid_local_positions,kl,c-5))
        matrix_rows = (global_ids == c) if c<5 else (final[parent] == c)
        weights = np.asarray(X[matrix_rows].mean(axis=0)).ravel()
        keywords[c] = [vec.get_feature_names_out()[i] for i in weights.argsort()[::-1][:12] if weights[i]>0]
        zrows = np.flatnonzero(final[positions] == c)
        distances = np.linalg.norm(Z[zrows] - km.cluster_centers_[idx], axis=1)
        order = positions[zrows[np.argsort(distances)]]
        long = order[df.n_token.to_numpy()[order]>=5]
        examples[c] = (long if len(long)>=3 else order)[:3].tolist()
        rows.append(dict(cluster=c,kode_cluster=KODE[c],nama_cluster=NAMA[c],jumlah=len(subset),
            rating_rata2=subset.score.mean(),persen_rating_1_2=100*(subset.score<=2).mean(),
            jumlah_english=int(subset.is_english.sum()),kata_kunci=', '.join(keywords[c])))
    model['kata_kunci'] = keywords
    model['ulasan_wakil'] = examples
    md, dd = M/'final', D/'final'
    md.mkdir(exist_ok=True); dd.mkdir(exist_ok=True)
    joblib.dump(model, md/'roblox_model.joblib', compress=3)
    cache = json.loads((M/'stem_cache.json').read_text(encoding='utf8'))
    cache.update(json.loads((R1/'stem_cache_tambahan.json').read_text(encoding='utf8')))
    (md/'stem_cache.json').write_text(json.dumps(cache,ensure_ascii=False),encoding='utf8')
    df.to_csv(dd/'ulasan_clustered.csv',index=False)
    pd.DataFrame(rows).to_csv(dd/'ringkasan_cluster.csv',index=False)
    aspects = ['gameplay','graphics','monetization','performance']
    asp = {NAMA[c]:{a:100*df.loc[df.cluster==c,'Aspect_all'].fillna('').str.split('|').map(lambda z:a in z).mean()
                    for a in aspects} for c in NAMA}
    pd.DataFrame.from_dict(asp,orient='index').rename_axis('nama_cluster').to_csv(dd/'cluster_vs_aspect.csv')
    print('Assignment dan inferensi identik dengan notebook:', df.groupby(['cluster','status']).size().to_dict(), flush=True)
    print('ARI global/lokal:',ag,al,'; fitur global/lokal:', Xg.shape[1], Xl.shape[1],flush=True)

if __name__ == '__main__':
    main()
