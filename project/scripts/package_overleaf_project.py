#!/usr/bin/env python3
"""Package the actual LaTeX dependency graph for direct Overleaf upload."""
from pathlib import Path
import re,json,zipfile
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'docs/paper_economic_latex_2026-11-02'
MAINS=['elsarticle-template-harv.tex','manuscript_en.tex','supplementary_results.tex']
files=set(MAINS)|{'elsarticle.cls','cas-refs.bib','elsarticle-harv.bst','elsarticle.dtx','elsarticle.ins','manifest.txt'}
queue=list(MAINS)
while queue:
 name=queue.pop();text=(D/name).read_text()
 for rel in re.findall(r'\\input\{([^}]+)\}',text):
  child=rel if rel.endswith('.tex') else rel+'.tex'
  if child not in files:files.add(child);queue.append(child)
 for rel in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',text):files.add(rel)
for f in files:assert (D/f).is_file(),f
fonts_root=next(Path('/tmp/airport-latex-cache').rglob('UnBatang.ttf')).parent
font_names=['UnBatang.ttf','UnBatangBold.ttf'];assert all((fonts_root/f).is_file() for f in font_names)
readme='''# Overleaf 업로드 및 컴파일 파일

ZIP 전체를 새 Overleaf 프로젝트로 업로드하고 Compiler를 XeLaTeX로 지정한다.

## 메인 파일 — 각각 독립적으로 컴파일

| 용도 | Main document |
| --- | --- |
| 국문 원고 | elsarticle-template-harv.tex |
| 영문 원고 | manuscript_en.tex |
| 전체 결과 보충자료 | supplementary_results.tex |

본문은 sections/ko 또는 sections/en, 표는 tables/ko 또는 tables/en에서 자동으로 읽는다. 이 하위 파일들은 개별 Main document로 설정하지 않는다. 참고문헌은 BibTeX/elsarticle-harv이며 Overleaf가 재컴파일 중 처리한다.

## 공통 필요 파일

- elsarticle.cls
- cas-refs.bib
- elsarticle-harv.bst
- UnBatang.ttf / UnBatangBold.ttf (이 업로드 ZIP에 포함)
- figures/three_path_comparison.pdf
- figures/front_family_changes.pdf
- 선택한 언어의 sections/ 및 tables/ 전체

elsarticle.dtx / elsarticle.ins / manifest.txt와 글꼴 라이선스 문서는 배포 원본/라이선스 자료다.

## 실제 의존 파일 전체 목록

'''
readme+='\n'.join('- '+f for f in sorted(files|set(font_names)))+'\n'
readme+='''\n## 공식 안내

- 프로젝트 업로드: https://docs.overleaf.com/managing-projects-and-files/uploading-a-project
- Main document: https://docs.overleaf.com/getting-started/recompiling-your-project/the-main-document
- XeLaTeX 설정: https://docs.overleaf.com/getting-started/recompiling-your-project/selecting-a-tex-live-version-and-latex-compiler
'''
(D/'OVERLEAF_FILES.md').write_text(readme)
notice='''UnBatang.ttf and UnBatangBold.ttf are unmodified Un-fonts.
Copyright © 1998–2008 Koaunghi Un. Converted to TrueType by Won-kyu Park.
License: GNU General Public License version 2.
Upstream distribution/source: https://ctan.org/pkg/unfonts-core
The original font names and embedded copyright/license metadata are preserved.
The license text is in FONT_LICENSE_GPL2.txt.
'''
with zipfile.ZipFile(D/'overleaf_upload.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in sorted(files):z.write(D/f,f)
 for f in font_names:z.write(fonts_root/f,f)
 z.writestr('OVERLEAF_FILES.md',readme);z.writestr('FONT_NOTICE.txt',notice);z.write('/usr/share/common-licenses/GPL-2','FONT_LICENSE_GPL2.txt')
(D/'overleaf_manifest.json').write_text(json.dumps({'status':'packaged','compiler':'XeLaTeX','main_documents':MAINS,'files':sorted(files|set(font_names)),'all_input_and_graphics_dependencies_present':True,'fonts_included':True,'no_generated_pdfs_or_auxiliaries':True},indent=2))
print('Overleaf upload ZIP prepared:',len(files),'LaTeX/source dependencies plus two fonts and license/readme files')
