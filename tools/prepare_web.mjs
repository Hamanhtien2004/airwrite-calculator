import {mkdir,copyFile,readdir} from 'node:fs/promises';
import path from 'node:path';
import {build} from 'esbuild';
const root=process.cwd();
const target=path.join(root,'web','public','vendor');
await mkdir(target,{recursive:true});
for(const file of await readdir(path.join(root,'node_modules','onnxruntime-web','dist'))){
  if(/\.wasm$|^ort-wasm.*\.mjs$/.test(file)) await copyFile(path.join(root,'node_modules','onnxruntime-web','dist',file),path.join(target,file));
}
const models=path.join(root,'web','public','models');
await mkdir(models,{recursive:true});
await copyFile(path.join(root,'web','models','air_math_cnn.onnx'),path.join(models,'air_math_cnn.onnx'));
await copyFile(path.join(root,'web','models','hand_landmarker.task'),path.join(models,'hand_landmarker.task'));
const handVendor=path.join(target,'mediapipe');
await mkdir(handVendor,{recursive:true});
for(const file of await readdir(path.join(root,'node_modules','@mediapipe','tasks-vision','wasm'))){
  if(/\.(js|wasm)$/.test(file)) await copyFile(path.join(root,'node_modules','@mediapipe','tasks-vision','wasm',file),path.join(handVendor,file));
}
await build({stdin:{contents:"export {FilesetResolver,HandLandmarker} from '@mediapipe/tasks-vision';",resolveDir:root},bundle:true,format:'iife',globalName:'AirWriteVision',platform:'browser',target:'es2022',minify:true,outfile:path.join(handVendor,'vision.js')});
await copyFile(path.join(root,'web','hand-tracking-worker.js'),path.join(root,'web','public','hand-tracking-worker.js'));
const downloads=path.join(root,'web','public','downloads');
await mkdir(downloads,{recursive:true});
for(const name of ['AirWrite_Gioi_Thieu_San_Pham.pptx','AirWrite_Cong_Nghe_Thuat_Toan.pptx']){
  await copyFile(path.join(root,'presentations',name),path.join(downloads,name));
}
console.log('Prepared CNN, hand landmarker, local WASM runtimes and presentation downloads.');
