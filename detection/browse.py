"""Write a local HTML gallery of annotated images for checking a prepared dataset."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from detection.prepare import SPLITS

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Dataset browser</title>
<style>
body{font:14px system-ui;margin:16px;background:#f5f5f5;color:#222}
header{display:flex;gap:16px;align-items:center;margin-bottom:12px;flex-wrap:wrap}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}
figure{margin:0;background:#fff;padding:8px;border:1px solid #ddd}
.frame{position:relative}img{width:100%;display:block}
svg{position:absolute;inset:0;width:100%;height:100%}
rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}
figcaption{margin-top:6px;overflow-wrap:anywhere}
</style>
<header><label>Split <select id="split"></select></label><label>Label <select id="label"></select></label>
<span id="count"></span><button id="previous">Previous</button><button id="next">Next</button></header><main></main>
<script>
const DATA=__DATA__, PER_PAGE=60, $=id=>document.getElementById(id), NS='http://www.w3.org/2000/svg';
let page=0;
const colour=label=>`hsl(${DATA.labels.indexOf(label)*360/DATA.labels.length} 90% 42%)`;
for(const [id,values] of [['split',DATA.splits],['label',[...DATA.labels,'(no boxes)']]]){
  for(const v of ['all',...values]) $(id).add(new Option(v));
  $(id).onchange=()=>{page=0;render()};
}
$('previous').onclick=()=>{page--;render()}; $('next').onclick=()=>{page++;render()};
function render(){
  const split=$('split').value,label=$('label').value;
  const items=DATA.images.filter(i=>(split==='all'||i.split===split)&&(label==='all'||
    (label==='(no boxes)'?!i.boxes.length:i.boxes.some(b=>b[0]===label))));
  const pages=Math.max(1,Math.ceil(items.length/PER_PAGE));
  $('count').textContent=`${items.length} images, page ${page+1} of ${pages}`;
  $('previous').disabled=page===0; $('next').disabled=page>=pages-1;
  document.querySelector('main').replaceChildren(...items.slice(page*PER_PAGE,(page+1)*PER_PAGE).map(i=>{
    const figure=document.createElement('figure'),frame=document.createElement('div');
    const img=new Image(),svg=document.createElementNS(NS,'svg'),caption=document.createElement('figcaption');
    frame.className='frame'; img.loading='lazy'; img.alt=i.file;
    img.src='images/'+i.file.split('/').map(encodeURIComponent).join('/');
    svg.setAttribute('viewBox',`0 0 ${i.width} ${i.height}`);
    caption.append(`${i.split}: ${i.file} `);
    for(const [name,x,y,width,height] of i.boxes){
      const rect=document.createElementNS(NS,'rect'),tag=document.createElement('span');
      for(const [k,v] of Object.entries({x,y,width,height,stroke:colour(name)})) rect.setAttribute(k,v);
      svg.append(rect); tag.textContent=name+' '; tag.style.color=colour(name); caption.append(tag);
    }
    frame.append(img,svg); figure.append(frame,caption); return figure;
  }));
}
render();
</script></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training/data/synthetic"))
    args = parser.parse_args()

    images, labels = [], []
    for split in SPLITS:
        path = args.data / f"{split}.json"
        if not path.exists():
            raise SystemExit(f"{path} not found; run python -m detection.prepare first.")
        coco = json.loads(path.read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in coco["categories"]}
        labels = list(names.values())
        boxes = defaultdict(list)
        for annotation in coco["annotations"]:
            boxes[annotation["image_id"]].append([names[annotation["category_id"]], *annotation["bbox"]])
        images += [{"split": split, "file": i["file_name"], "width": i["width"], "height": i["height"],
                    "boxes": boxes[i["id"]]} for i in coco["images"]]
    # Escaping "<" keeps file names from closing the script element.
    data = json.dumps({"splits": SPLITS, "labels": labels, "images": images}).replace("<", "\\u003c")
    output = args.data / "browse.html"
    output.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(f"Wrote {output.resolve()}")


if __name__ == "__main__":
    main()
