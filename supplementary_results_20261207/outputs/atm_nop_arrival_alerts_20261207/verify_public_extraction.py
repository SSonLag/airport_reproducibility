from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,tempfile,urllib.request
import fitz
here=Path(__file__).resolve().parent
expected=json.loads((here/'nop_input.json').read_text())
with tempfile.TemporaryDirectory() as tmp:
 tmp=Path(tmp)
 for e,(date,start,n,url,sha,seq) in expected.items():
  with urllib.request.urlopen(url,timeout=45) as r: b=r.read()
  assert hashlib.sha256(b).hexdigest()==sha,e
  (tmp/f'{e}.pdf').write_bytes(b)
  d=fitz.open(stream=b,filetype='pdf')
  refs=d[n-1].get_images(full=True); x=max(refs,key=lambda v:v[2]*v[3])[0]
  z=d.extract_image(x); (tmp/f'{e}_{n}.{z["ext"]}').write_bytes(z['image'])
 (tmp/'sources').write_bytes((here/'sources').read_bytes())
 subprocess.run([sys.executable,str(here/'extract_nop.py')],cwd=tmp,check=True)
 assert json.loads((tmp/'nop_input.json').read_text())==expected
 print('Verified all 7 source PDFs and all alert cells against saved results.')
