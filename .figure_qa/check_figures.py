from pathlib import Path
import subprocess, sys, json
from concurrent.futures import ThreadPoolExecutor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
root=Path.cwd()
qa=root/'.figure_qa'
skill=Path('C:/Users/liuch/.codex/skills/nature-figure/scripts')
files=sorted((root/'graph').glob('*.pdf'))
def audit(p):
    statuses=[]
    for tool,args in [('audit_pdf_text.py',['--min-pt','5','--json']),('audit_figure_collisions.py',['--json-out',str(qa/(p.stem+'.collision.json'))])]:
        r=subprocess.run([sys.executable,str(skill/tool),str(p),*args],capture_output=True,text=True,encoding='utf-8',errors='replace')
        (qa/(p.stem+'.'+tool+'.txt')).write_text(r.stdout+r.stderr,encoding='utf-8')
        statuses.append(r.returncode)
    return {'file':p.name,'exit_codes':statuses}
with ThreadPoolExecutor(max_workers=4) as pool:
    results=list(pool.map(audit,files))
(qa/'audit_summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print('Audited:',len(results),'failures:',[r for r in results if any(r['exit_codes'])])
fig,axes=plt.subplots(9,3,figsize=(10.5,24.75))
for ax,p in zip(axes.flat,files):
    ax.imshow(mpimg.imread(p.with_suffix('.png')))
    ax.axis('off')
fig.subplots_adjust(left=0,right=1,bottom=0,top=1,wspace=0.02,hspace=0.02)
fig.savefig(qa/'contact_sheet.png',dpi=100)
plt.close(fig)
