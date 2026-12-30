"""Pemeriksaan artefak produksi (bukan evaluasi prediksi out-of-sample)."""
from io import StringIO
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from streamlit.testing.v1 import AppTest
import sys
base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
from preprocessing import Preprocessor
from final_model import predict_clean, prediksi_csv

model = joblib.load(base/'model/final/roblox_model.joblib')
pp = Preprocessor(base/'model/preprocessing_config.json',base/'model/final/stem_cache.json')
d = pd.read_csv(base/'data/final/ulasan_clustered.csv',dtype={'kode_cluster':str})
assert len(d)==7685
assert d.cluster.value_counts().to_dict() == {6:2349,3:1274,1:1203,0:1080,5:732,2:550,4:492,-1:5}
assert d.status.value_counts().to_dict() == {'teralokasi':7680,'tanpa_fitur_global':4,'tanpa_fitur_lokal':1}
assert int(d.is_english.sum()) == 321
with threadpool_limits(limits=2):
    texts = d.original_text.map(pp.preprocess)
    assert texts.equals(d.text_with_stemming)
    glob, final, status = predict_clean(texts,model)
    np.testing.assert_array_equal(glob,d.cluster_global)
    np.testing.assert_array_equal(final,d.cluster)
    np.testing.assert_array_equal(status,d.status)
print('PASS: 7.685/7.685 preprocessing, assignment global, label akhir dan status cocok.')

csv = pd.read_csv(StringIO('original_text\n"I lost my avatar items, please refund my Robux"\n"aku suka banget main roblox sama teman"\n"main account update login"\n"x"\n""\n'),keep_default_na=True,skip_blank_lines=False)
with threadpool_limits(limits=2):
    out = prediksi_csv(csv,'original_text',model,pp)
assert len(out)==len(csv)
assert out.cluster.iloc[0]==0
assert out.kode_cluster.iloc[1]=='5.0'
assert out.cluster.iloc[3]==-1
assert out.cluster.iloc[4]==-1
assert pd.read_csv(StringIO(out.to_csv(index=False))).shape==out.shape
print('PASS: prediksi CSV Inggris/Indonesia, teks pendek/kosong, ekspor CSV.')

a=AppTest.from_file(str(base/'app.py'),default_timeout=90).run()
assert not a.exception
assert len(a.tabs)==4
for teks, kode in [('I lost my avatar items, please refund my Robux','0'),
                   ('aku suka banget main roblox sama teman','5.0'),('x','—')]:
    a.text_area[0].set_value(teks)
    a.button[0].click().run()
    assert not a.exception
    assert a.session_state['hasil_prediksi']['kode']==kode
a.selectbox(key='jelajah_cluster').set_value(6).run()
assert not a.exception
a.selectbox[1].set_value('Inggris terdeteksi').run()
assert not a.exception
print('PASS: 4 tab Streamlit, prediksi global/lokal, teks pendek, jelajah C5.1 dan filter Inggris.')
