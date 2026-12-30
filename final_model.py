"""Inferensi dua tahap untuk model produksi; tanpa filter bahasa."""
import numpy as np
from sklearn.preprocessing import normalize

NAMA = {
    0: 'Item hilang & Robux tidak dikembalikan',
    1: 'Pujian: bagus & banyak map',
    2: 'Lag & performa',
    3: 'Pujian: seru & mabar',
    4: 'Bug & permintaan perbaikan',
    5: 'Pengalaman bermain & kendala',
    6: 'Campuran: akun, update & akses',
}
KODE = {0:'0', 1:'1', 2:'2', 3:'3', 4:'4', 5:'5.0', 6:'5.1'}

def transform(vec, svd, texts):
    X = vec.transform(texts)
    valid = X.getnnz(axis=1) > 0
    Z = normalize(svd.transform(X[valid])) if valid.any() else np.empty((0, svd.n_components))
    return valid, Z

def predict_clean(texts, model):
    """Hasil sejajar dengan input bersih; -1 menandai tidak teralokasi."""
    texts = list(texts)
    global_ids = np.full(len(texts), -1, dtype=int)
    final = global_ids.copy()
    status = np.full(len(texts), 'tanpa_fitur_global', dtype=object)
    vg, Zg = transform(model['vectorizer'], model['svd'], texts)
    if vg.any():
        global_ids[vg] = model['global_kmeans'].predict(Zg)
        final[vg] = global_ids[vg]
        status[vg] = 'teralokasi'
    parent = np.flatnonzero(global_ids == model['parent_cluster'])
    final[parent] = -1
    status[parent] = 'tanpa_fitur_lokal'
    if len(parent):
        vl, Zl = transform(model['local_vectorizer'], model['local_svd'], [texts[i] for i in parent])
        if vl.any():
            final[parent[vl]] = model['local_kmeans'].predict(Zl) + 5
            status[parent[vl]] = 'teralokasi'
    return global_ids, final, status

def prediksi(teks_asli, model, pp):
    bersih = pp.preprocess(teks_asli) if teks_asli is not None else ''
    out = {'bersih': bersih, 'cluster': -1, 'cluster_global': -1,
           'kode': '—', 'nama': 'Tidak teralokasi', 'status': 'token_kurang',
           'jarak': None, 'jarak_global': None, 'jarak_lokal': None}
    if not pp.cukup_panjang(bersih):
        return out
    vg, Zg = transform(model['vectorizer'], model['svd'], [bersih])
    if not vg[0]:
        out['status'] = 'tanpa_fitur_global'
        return out
    c = int(model['global_kmeans'].predict(Zg)[0])
    out['cluster_global'] = c
    out['jarak_global'] = model['global_kmeans'].transform(Zg)[0]
    if c == model['parent_cluster']:
        vl, Zl = transform(model['local_vectorizer'], model['local_svd'], [bersih])
        if not vl[0]:
            out['status'] = 'tanpa_fitur_lokal'
            out['kode'] = '5.tidak_teralokasi'
            return out
        out['jarak_lokal'] = model['local_kmeans'].transform(Zl)[0]
        c = 5 + int(model['local_kmeans'].predict(Zl)[0])
    out.update(cluster=c, kode=KODE[c], nama=NAMA[c], status='teralokasi')
    return out


def prediksi_csv(df, kolom, model, pp):
    """Prediksi seluruh baris CSV; nilai kosong tetap ada dan tidak teralokasi."""
    hasil = [prediksi(t, model, pp) for t in df[kolom].fillna('').astype(str)]
    return df.assign(teks_bersih=[x['bersih'] for x in hasil],
                     cluster=[x['cluster'] for x in hasil],
                     cluster_global=[x['cluster_global'] for x in hasil],
                     kode_cluster=[x['kode'] for x in hasil],
                     status=[x['status'] for x in hasil],
                     nama_cluster=[x['nama'] for x in hasil])
