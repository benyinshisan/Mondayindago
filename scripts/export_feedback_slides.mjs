// Render the validated editable deck for PDF delivery and per-slide review.
// Author: 陈博文 2260031814. ARTIFACT_TOOL_ENTRY is supplied by the local runtime.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const {PresentationFile,FileBlob,registerPdfFontFace}=await import(pathToFileURL(process.env.ARTIFACT_TOOL_ENTRY).href);
if(!process.env.PDF_FONT_DIR)throw new Error('PDF_FONT_DIR must contain the local Microsoft YaHei regular and bold TTF faces.');
for(const [file,weight] of [['regular.ttf',400],['bold.ttf',700]]){
 registerPdfFontFace({family:'Microsoft YaHei',style:'normal',weight,source:new Uint8Array(await fs.readFile(path.join(process.env.PDF_FONT_DIR,file)))});
}
const source=path.resolve(process.argv[2]);const out=path.resolve(process.argv[3]);
await fs.mkdir(out,{recursive:true});
const deck=await PresentationFile.importPptx(await FileBlob.load(source));
const pdf=await deck.export({format:'pdf'});
await fs.writeFile(out+'/presentation.pdf',new Uint8Array(await pdf.arrayBuffer()));
for(const [i,slide] of deck.slides.items.entries()){
 const blob=await deck.export({slide,format:'png',scale:1});
 await fs.writeFile(out+`/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await blob.arrayBuffer()));
}
console.log(JSON.stringify({source,out,slides:deck.slides.items.length}));
