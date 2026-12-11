import {MarkerTracker, StrokeRecorder, safeEvalMath} from './core.js';
import {HandGestureController} from './hand-gesture.js';

const $=id=>document.getElementById(id);
const canvas=$('traceCanvas'), ctx=canvas.getContext('2d',{willReadFrequently:true});
const video=$('cameraVideo'), overlay=$('cameraOverlay'), overlayCtx=overlay.getContext('2d');
const processingCanvas=document.createElement('canvas');
processingCanvas.width=640; processingCanvas.height=480;
const processingCtx=processingCanvas.getContext('2d',{willReadFrequently:true});
const tracker=new MarkerTracker(), recorder=new StrokeRecorder();
const gesture=new HandGestureController();
const base=new URL(import.meta.env.BASE_URL,location.href);
let writingArmed=false, trackingMode='hand', handWorker=null, handReady=false, handBusy=false;
let handRequest=0, handEpoch=0, handTimer=null, frameWatchdog=null, lastCameraTimestamp=0;
let lastHandFrame=null;
let stream=null, cameraGeneration=0, modelReady=false, busy=false, revision=0, requestId=0;
let activePointer=null, mousePrevious=null, predictions=[], history=[], undoSource=null;
let worker=null, frameTimestamp=0, lastVideoTime=-1, manualPause=false, held=new Set();
let modelTimer=null, nextCommand=false, previousResultVisible=false;
ctx.fillStyle='#fff';ctx.fillRect(0,0,640,480);
function notice(message){$('notice').textContent=message;}
function setBlank(blank){$('traceEmpty').hidden=!blank;}
function remember(source){history.push(ctx.getImageData(0,0,640,480));if(history.length>20)history.shift();undoSource=source;}
function changed(){revision++;setBlank(false);if(predictions.length&&!previousResultVisible)notice('Nét viết đã thay đổi. Nhận diện lại để cập nhật kết quả.');}
function draw(line){if(!line)return;const [a,b]=line;ctx.lineWidth=7;ctx.strokeStyle='#141414';ctx.lineCap='round';ctx.lineJoin='round';ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();ctx.fillStyle='#141414';ctx.beginPath();ctx.arc(...b,3.5,0,Math.PI*2);ctx.fill();changed();}
function updatePause(){handEpoch++;recorder.setPaused(manualPause||held.size>0||activePointer!==null);recorder.endStroke();tracker.reset();gesture.reset();$('penStatus').textContent=recorder.paused?'Đang nhấc bút':writingArmed?'Giơ ngón trỏ để viết':'Chưa cho phép viết';}
function clearResults(){predictions=[];$('predictions').replaceChildren();$('expression').value='';$('result').textContent='= …';$('inferenceTiming').textContent='';}
function clear(){ctx.fillStyle='#fff';ctx.fillRect(0,0,640,480);history=[];recorder.clear();tracker.reset();mousePrevious=null;activePointer=null;nextCommand=false;previousResultVisible=false;$('commandResult').hidden=true;updatePause();revision++;setBlank(true);clearResults();notice('Đã xóa bảng. Sẵn sàng cho phép tính mới.');}
function beginNextCommand(){
  if(!nextCommand||busy)return;
  ctx.fillStyle='#fff';ctx.fillRect(0,0,640,480);history=[];recorder.clear();tracker.reset();revision++;setBlank(true);
  nextCommand=false;previousResultVisible=true;
  notice('Đang viết phép mới. Kết quả vừa tính vẫn được giữ lại bên dưới.');
}
function undo(){if(!history.length)return;ctx.putImageData(history.pop(),0,0);handEpoch++;gesture.reset();recorder.endStroke?.();tracker.reset();revision++;const pixels=ctx.getImageData(0,0,640,480).data;setBlank(!pixels.some((v,i)=>i%4!==3&&v<200));notice('Đã hoàn tác nét gần nhất. Nhận diện lại để cập nhật kết quả.');}
function point(event){const r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(639,(event.clientX-r.left)*640/r.width)),Math.max(0,Math.min(479,(event.clientY-r.top)*480/r.height))];}
canvas.addEventListener('pointerdown',event=>{if(event.button!==0||busy)return;event.preventDefault();beginNextCommand();canvas.focus();canvas.setPointerCapture(event.pointerId);activePointer=event.pointerId;remember('pointer');mousePrevious=point(event);updatePause();draw([mousePrevious,mousePrevious]);});
canvas.addEventListener('pointermove',event=>{if(activePointer!==event.pointerId)return;const p=point(event);draw([mousePrevious||p,p]);mousePrevious=p;});
function endPointer(event){if(activePointer!==event.pointerId)return;activePointer=null;mousePrevious=null;updatePause();}
canvas.addEventListener('pointerup',endPointer);canvas.addEventListener('pointercancel',endPointer);canvas.addEventListener('lostpointercapture',endPointer);
$('clear').addEventListener('click',clear);$('undo').addEventListener('click',undo);
$('pause').addEventListener('change',event=>{manualPause=event.target.checked;updatePause();});
function inInput(){return !!document.activeElement?.closest('input, textarea, select, [contenteditable="true"]');}
window.addEventListener('keydown',event=>{if(inInput())return;const key=event.key.toLowerCase();if((key===' '||key==='enter')&&document.activeElement?.closest('button, a, summary'))return;if(key===' '||key==='p'){event.preventDefault();held.add(key);updatePause();}else if(key==='enter'){event.preventDefault();recognize();}else if(key==='c')clear();else if((event.ctrlKey||event.metaKey)&&key==='z'){event.preventDefault();undo();}});
window.addEventListener('keyup',event=>{const key=event.key.toLowerCase();if(held.delete(key)){event.preventDefault();updatePause();}});
window.addEventListener('blur',()=>{held.clear();activePointer=null;mousePrevious=null;handEpoch++;recorder.setPaused(manualPause);recorder.endStroke();gesture.update([],performance.now(),{armed:writingArmed});});
document.addEventListener('visibilitychange',()=>{if(document.hidden){recorder.endStroke();gesture.update([],performance.now(),{armed:writingArmed});}});

function calculate(){const output=safeEvalMath($('expression').value);const errors={'Empty':'Hãy nhập biểu thức','Invalid Expression':'Biểu thức không hợp lệ','Error: Div by 0':'Không thể chia cho 0'};$('result').textContent=errors[output]||`= ${output}`;if(nextCommand||previousResultVisible)showCommandResult();}
function showCommandResult(){
  $('commandResult').hidden=false;
  $('commandResult').textContent=`Phép vừa tính: ${$('expression').value} ${$('result').textContent}. Giơ ngón trỏ để viết phép mới.`;
}
$('calculationForm').addEventListener('submit',event=>{event.preventDefault();calculate();});
function renderPredictions(){const container=$('predictions');container.replaceChildren();predictions.forEach((prediction,i)=>{const button=document.createElement('button');button.type='button';button.className=`prediction${i===0?' selected':''}`;button.setAttribute('role','listitem');const expression=document.createElement('span');expression.textContent=prediction.expression;const confidence=document.createElement('span');confidence.textContent=`Điểm ${(100*prediction.confidence).toFixed(1)}%`;button.append(expression,confidence);button.addEventListener('click',()=>{$('expression').value=prediction.expression;calculate();container.querySelectorAll('button').forEach(b=>b.classList.toggle('selected',b===button));});container.append(button);});}

function initModel(){
  $('modelStatus').textContent='Đang tải mô hình nhận diện…';$('recognize').disabled=true;
  worker=new Worker(new URL('./recognition-worker.js',import.meta.url),{type:'module'});
  worker.addEventListener('error',event=>{busy=false;modelReady=false;$('modelStatus').textContent='Không tải được mô hình';$('recognize').disabled=true;notice(`Lỗi tải bộ nhận diện. Bạn vẫn có thể nhập biểu thức để tính. ${event.message||''}`);});
  worker.addEventListener('message',event=>{
    const message=event.data;
    if(message.type==='ready'){modelReady=true;clearTimeout(modelTimer);$('modelStatus').textContent='Mô hình đã sẵn sàng';$('recognize').disabled=false;return;}
    if(message.type==='error'){busy=false;$('recognize').disabled=!modelReady;clearTimeout(modelTimer);if(!modelReady)$('modelStatus').textContent='Không tải được mô hình';notice(message.error||message.message||'Không nhận diện được. Hãy thử lại.');return;}
    if(message.type!=='result'||message.id!==requestId)return;
    busy=false;$('recognize').disabled=!modelReady;
    if(revision!==submitted.revision){notice('Nét viết đã thay đổi trong lúc nhận diện. Hãy nhận diện lại.');return;}
    predictions=message.predictions||[];previousResultVisible=false;renderPredictions();$('inferenceTiming').textContent=`${message.inferenceMs.toFixed(1)} ms`;
    if(predictions.length&&$('expression').value===submitted.expression){$('expression').value=predictions[0].expression;calculate();notice('Đã nhận diện. Chọn dự đoán khác hoặc sửa biểu thức nếu cần.');}
    else if(predictions.length)notice('Dự đoán đã cập nhật. Biểu thức bạn đang chỉnh sửa được giữ lại.');
    else notice('Bảng đang trống hoặc nét quá nhỏ. Hãy viết lớn hơn.');
    if(submitted.gesture&&predictions.length){
      nextCommand=true;
      showCommandResult();
      notice('Đã chốt phép tính bằng nắm tay. Giơ ngón trỏ để bắt đầu bảng mới; kết quả vừa tính được giữ lại.');
    }
  });
  const base=new URL(import.meta.env.BASE_URL,location.href);
  worker.postMessage({type:'init',modelUrl:new URL('models/air_math_cnn.onnx',base).href,wasmPath:new URL('vendor/',base).href});
  modelTimer=setTimeout(()=>{if(!modelReady)notice('Mô hình đang tải lâu hơn dự kiến. Kiểm tra kết nối mạng; bộ tính văn bản vẫn dùng được.');},30000);
}
let submitted={revision:0,expression:''};
function recognize(source='manual'){if(busy||(nextCommand&&source==='gesture'))return false;if(!modelReady){notice('Đợi mô hình tải xong trước khi nhận diện.');return false;}const image=ctx.getImageData(0,0,640,480);if(!image.data.some((v,i)=>i%4===0&&v<200)){notice('Bảng đang trống. Viết bằng tay trước camera hoặc kéo chuột trên bảng.');return false;}busy=true;requestId++;submitted={revision,expression:$('expression').value,gesture:source==='gesture'};recorder.endStroke();$('recognize').disabled=true;notice(source==='gesture'?'Đã nắm tay chốt lệnh. Đang nhận diện phép tính…':'Đang nhận diện nét viết…');worker.postMessage({type:'recognize',id:requestId,width:640,height:480,pixels:image.data},[image.data.buffer]);return true;}
$('recognize').addEventListener('click',recognize);

function setArmed(value){
  writingArmed=Boolean(value); handEpoch++;gesture.reset();recorder.endStroke();tracker.reset();
  $('armWriting').textContent=writingArmed?'Tạm dừng viết':trackingMode==='hand'?'Tiếp tục viết':'Cho phép viết';
  $('armWriting').setAttribute('aria-pressed',String(writingArmed));
  updatePause();
}
function updateArmButton(){$('armWriting').disabled=!stream||(trackingMode==='hand'&&!handReady);}
function handFailure(message){
  handWorker?.terminate();handWorker=null;handReady=false;handBusy=false;clearTimeout(handTimer);
  setArmed(false);updateArmButton();
  $('trackingStatus').textContent='Không tải được bộ theo dõi tay';
  $('gestureFeedback').hidden=false;$('gestureFeedback').textContent='Không tải được bộ nhận diện tay';
  notice(`Không thể nhận diện bàn tay: ${message}. Bảng chuột vẫn dùng được. Bấm Tắt camera rồi Bật camera để thử lại.`);
}
function initHandTracker(){
  if(handReady||handWorker)return;
  $('trackingStatus').textContent='Đang tải mô hình bàn tay…';
  const current=new Worker(new URL('hand-tracking-worker.js',base));
  handWorker=current;
  current.onerror=event=>{if(handWorker===current)handFailure(event.message||'Lỗi bộ theo dõi');};
  current.onmessage=({data})=>{
    if(handWorker!==current)return;
    if(data.type==='loading'){if(stream&&trackingMode==='hand'){$('trackingStatus').textContent=data.message;$('gestureFeedback').hidden=false;$('gestureFeedback').textContent=data.message;}return;}
    if(data.type==='ready'){clearTimeout(handTimer);handReady=true;if(stream&&trackingMode==='hand'){setArmed(true);$('trackingStatus').textContent='Sẵn sàng · giơ ngón trỏ vào khung hình';}updateArmButton();return;}
    if(data.type==='error'){handFailure(data.message);return;}
    if(data.type!=='hand')return;
    handBusy=false;
    const frame=lastHandFrame;
    if(!stream||document.hidden||trackingMode!=='hand'||!frame||data.id!==frame.id||frame.generation!==cameraGeneration||frame.epoch!==handEpoch)return;
    const now=performance.now();
    if(now-frame.sentAt>500){gesture.update([],now,{armed:writingArmed});recorder.endStroke();$('penStatus').textContent='Theo dõi chậm, đang ngắt nét';return;}
    const output=gesture.update(data.landmarks,now,{armed:writingArmed,paused:recorder.paused||busy});
    recordCameraPoint(output.drawing?output.point.map((v,i)=>v*[640,480][i]):null,now);
    renderCameraOverlay(output.point?.map((v,i)=>v*[640,480][i]),output.landmarks,output.drawing);
    $('trackingStatus').textContent=output.landmarks?.length===21?'Đã thấy bàn tay · 21 điểm':'Chưa thấy tay · đưa cả bàn tay vào vùng đủ sáng';
    $('penStatus').textContent=!writingArmed?'Đã tạm dừng viết':recorder.paused?'Đang nhấc bút':busy?'Đang nhận diện phép tính…':output.state==='point'?'Đang viết theo ngón trỏ':output.state==='stabilizing'?'Giữ ngón trỏ để bắt đầu nét…':output.state==='submitted'?(nextCommand?'Đã chốt · giơ ngón trỏ để viết phép mới':'Đã chốt bằng nắm tay'):output.pose==='fist'?`Giữ nắm tay để chốt… ${Math.round(output.fistProgress*100)}%`:output.point?'Đang nhấc bút · giơ ngón trỏ để viết':'Chưa thấy tay · đã ngắt nét';
    $('gestureFeedback').hidden=false;$('gestureFeedback').textContent=$('penStatus').textContent;
    if(output.submit)recognize('gesture');
    updateFrameTiming(now,data.inferenceMs);
  };
  current.postMessage({type:'init',modelUrl:new URL('models/hand_landmarker.task',base).href,wasmPath:new URL('vendor/mediapipe/',base).href});
  handTimer=setTimeout(()=>{if(!handReady&&handWorker===current)handFailure('Tải tài nguyên quá 90 giây. Kiểm tra kết nối rồi thử lại');},90000);
}
function recordCameraPoint(point,now){
  if(!point){recorder.endStroke();return;}
  if(busy)return;
  beginNextCommand();
  const previous=recorder.current?.at(-1);
  if(previous&&Math.hypot(point[0]-previous[0],point[1]-previous[1])>95)recorder.endStroke();
  const count=recorder.strokes.length,line=recorder.update(point,now/1000);
  if(recorder.strokes.length>count)remember('camera');draw(line);
  if(recorder.full){setArmed(false);notice('Đã đạt giới hạn nét. Lưu ảnh rồi xóa bảng để viết tiếp.');}
}
const handConnections=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
function renderCameraOverlay(point,landmarks=null,drawing=false){
  overlayCtx.clearRect(0,0,640,480);
  const trace=ctx.getImageData(0,0,640,480).data,ink=overlayCtx.createImageData(640,480);
  const mask=trackingMode==='marker'&&$('showMask').checked?tracker.lastMask:null;
  for(let p=0;p<640*480;p++){const i=p*4;if(mask){ink.data[i]=ink.data[i+1]=ink.data[i+2]=mask[p];ink.data[i+3]=255;}if(trace[i]<160){ink.data[i]=20;ink.data[i+1]=225;ink.data[i+2]=255;ink.data[i+3]=255;}}
  overlayCtx.putImageData(ink,0,0);
  if(landmarks){overlayCtx.strokeStyle='#79dcf2';overlayCtx.lineWidth=2;for(const [a,b] of handConnections){overlayCtx.beginPath();overlayCtx.moveTo(landmarks[a].x*640,landmarks[a].y*480);overlayCtx.lineTo(landmarks[b].x*640,landmarks[b].y*480);overlayCtx.stroke();}overlayCtx.fillStyle='#fff';for(const p of landmarks){overlayCtx.beginPath();overlayCtx.arc(p.x*640,p.y*480,3,0,Math.PI*2);overlayCtx.fill();}}
  if(point){overlayCtx.strokeStyle=drawing?'#67e6a0':'#ffd166';overlayCtx.lineWidth=3;overlayCtx.beginPath();overlayCtx.arc(point[0],point[1],10,0,Math.PI*2);overlayCtx.stroke();}
}
function updateFrameTiming(now,elapsed){const fps=frameTimestamp?1000/(now-frameTimestamp):0;frameTimestamp=now;$('frameTiming').textContent=`${fps.toFixed(0)} FPS · ${elapsed.toFixed(1)} ms/khung`;}
function stopCamera(){cameraGeneration++;setArmed(false);clearInterval(frameWatchdog);stream?.getTracks().forEach(track=>track.stop());stream=null;video.srcObject=null;overlayCtx.clearRect(0,0,640,480);$('gestureFeedback').hidden=true;$('cameraPlaceholder').hidden=false;$('startCamera').textContent='Bật camera';$('startCamera').setAttribute('aria-pressed','false');$('cameraStatus').textContent='Camera đang tắt';$('frameTiming').textContent='';updateArmButton();}
async function startCamera(){
  if(stream){stopCamera();return;}
  if(!navigator.mediaDevices?.getUserMedia){notice('Trình duyệt chưa hỗ trợ camera hoặc trang chưa chạy qua HTTPS. Bạn vẫn có thể vẽ bằng chuột.');return;}
  const generation=++cameraGeneration;
  $('startCamera').disabled=true;$('cameraStatus').textContent='Đang xin quyền camera…';
  try{
    const next=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},facingMode:'user'},audio:false});
    if(generation!==cameraGeneration){next.getTracks().forEach(track=>track.stop());return;}
    stream=next;video.srcObject=stream;await video.play();
    $('cameraPlaceholder').hidden=true;$('startCamera').textContent='Tắt camera';$('startCamera').setAttribute('aria-pressed','true');$('cameraStatus').textContent='Camera đã kết nối';
    $('gestureFeedback').hidden=false;$('gestureFeedback').textContent=handReady?'Giơ ngón trỏ để viết':'Đang tải bộ nhận diện tay…';
    setArmed(trackingMode==='hand'&&handReady);
    if(trackingMode==='hand')initHandTracker();updateArmButton();
    frameTimestamp=0;lastVideoTime=-1;lastCameraTimestamp=performance.now();
    notice('Giơ riêng ngón trỏ để viết. Mở bàn tay để chuyển nét. Nắm tay khoảng nửa giây để chốt phép tính.');
    frameWatchdog=setInterval(()=>{if(stream&&performance.now()-lastCameraTimestamp>500){gesture.update([],performance.now(),{armed:writingArmed});recorder.endStroke();}},200);
    scheduleFrame(generation);
  }catch(error){
    stopCamera();$('cameraStatus').textContent='Không mở được camera';
    notice(error.name==='NotAllowedError'?'Bạn chưa cho phép camera. Hãy mở quyền camera trong trình duyệt, hoặc vẽ bằng chuột.':`Không mở được camera: ${error.message}`);
  }finally{$('startCamera').disabled=false;}
}
function scheduleFrame(generation){if(!stream||generation!==cameraGeneration)return;const next=()=>{if(!stream||generation!==cameraGeneration)return;processFrame(performance.now());scheduleFrame(generation);};if(video.requestVideoFrameCallback)video.requestVideoFrameCallback(next);else requestAnimationFrame(next);}
function processFrame(now){
  if(video.currentTime===lastVideoTime||video.readyState<2)return;
  lastVideoTime=video.currentTime;lastCameraTimestamp=now;
  if(trackingMode==='hand'&&(!handReady||handBusy))return;
  processingCtx.setTransform(1,0,0,1,0,0);processingCtx.fillStyle='#142735';processingCtx.fillRect(0,0,640,480);
  const vw=video.videoWidth,vh=video.videoHeight,scale=Math.min(640/vw,480/vh);
  processingCtx.setTransform(-1,0,0,1,640,0);processingCtx.drawImage(video,(640-vw*scale)/2,(480-vh*scale)/2,vw*scale,vh*scale);processingCtx.setTransform(1,0,0,1,0,0);
  if(trackingMode==='hand'){
    handBusy=true;const request={id:++handRequest,generation:cameraGeneration,epoch:handEpoch,sentAt:now};lastHandFrame=request;
    createImageBitmap(processingCanvas).then(bitmap=>{if(!stream||request.generation!==cameraGeneration||trackingMode!=='hand'||!handWorker){bitmap.close();handBusy=false;return;}handWorker.postMessage({type:'track',id:request.id,bitmap,timestamp:now},[bitmap]);}).catch(error=>handFailure(error.message));
    return;
  }
  const started=performance.now(),point=tracker.track(processingCtx.getImageData(0,0,640,480));
  recordCameraPoint(writingArmed&&!recorder.paused?point:null,now);renderCameraOverlay(point);
  $('trackingStatus').textContent=point?'Đã thấy vùng màu xanh':'Chưa thấy bút xanh';
  $('penStatus').textContent=!writingArmed?'Chưa cho phép viết':recorder.paused?'Đang nhấc bút':point?'Đang viết bằng bút xanh':'Mất dấu bút · đã ngắt nét';
  $('gestureFeedback').hidden=false;$('gestureFeedback').textContent=$('penStatus').textContent;
  updateFrameTiming(now,performance.now()-started);
}
$('armWriting').addEventListener('click',()=>{setArmed(!writingArmed);notice(writingArmed?(trackingMode==='hand'?'Giơ ngón trỏ để viết, mở bàn tay để chuyển nét, nắm tay để chốt phép tính.':'Đã cho phép viết bằng bút xanh. Nhấc bút bằng Space/P khi chuyển nét.'):'Đã tạm dừng viết. Bấm Tiếp tục viết để dùng cử chỉ trở lại.');});
$('trackingMode').addEventListener('change',event=>{
  trackingMode=event.target.value;setArmed(!!stream&&trackingMode==='hand'&&handReady);
  $('hsvSettings').hidden=trackingMode!=='marker';
  $('gestureHelp').textContent=trackingMode==='hand'?'Giơ ngón trỏ để viết · Mở tay để chuyển nét · Nắm tay 0,5 giây để chốt · Giơ ngón trỏ để viết phép mới.':'Chế độ bút xanh có thể bắt nhầm áo hoặc đồ vật cùng màu. Bấm Cho phép viết khi đầu bút đã được nhận đúng; giữ Space/P để nhấc bút.';
  $('trackingStatus').textContent=trackingMode==='hand'?(handReady?'Bộ theo dõi tay đã sẵn sàng':'Chưa tải bộ theo dõi tay'):'Đang theo dõi màu xanh';
  if(stream&&trackingMode==='hand')initHandTracker();updateArmButton();
});
$('startCamera').addEventListener('click',startCamera);window.addEventListener('pagehide',stopCamera);

const hsvIds=['hMin','hMax','sMin','sMax','vMin','vMax'];
function updateHSV(){const values=hsvIds.map(id=>Number($(id).value));hsvIds.forEach((id,i)=>{$(`${id}Value`).value=values[i];});const lower=[values[0],values[2],values[4]],upper=[values[1],values[3],values[5]];if(lower.some((value,i)=>value>upper[i])){notice('Ngưỡng HSV thấp phải nhỏ hơn hoặc bằng ngưỡng cao.');return;}tracker.setHSV(lower,upper);recorder.endStroke?.();}
hsvIds.forEach(id=>$(id).addEventListener('input',updateHSV));$('resetHsv').addEventListener('click',()=>{hsvIds.forEach((id,i)=>{$(id).value=[95,130,120,255,70,255][i];});updateHSV();});
$('save').addEventListener('click',()=>{canvas.toBlob(blob=>{if(!blob)return;const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='airwrite-net-viet.png';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});});
const vectorGlyphs={
 '2':[[[0,10],[12,0],[42,0],[55,20],[52,35],[0,85],[55,85]]],
 '5':[[[55,0],[0,0],[0,39],[40,39],[55,52],[55,70],[38,85],[0,85]]],
 '1':[[[8,18],[25,0],[25,85]],[[6,85],[44,85]]],
 '4':[[[45,0],[0,55],[55,55]],[[45,0],[45,85]]],
 '8':[[[25,42],[0,24],[4,7],[24,0],[47,7],[52,25],[25,42],[0,61],[4,79],[25,87],[49,79],[52,61],[25,42]]],
 '9':[[[49,40],[26,45],[5,35],[0,15],[12,0],[39,0],[52,16],[49,40],[38,70],[9,85]]],
 '3':[[[0,0],[40,0],[54,16],[45,34],[22,42],[45,47],[55,65],[43,85],[0,85]]],
 '+':[[[0,42],[55,42]],[[27,15],[27,70]]],
 '-':[[[0,42],[55,42]]],
 '*':[[[0,12],[55,74]],[[55,12],[0,74]]],
 '/':[[[0,42],[55,42]],[[27,12],[27,12]],[[27,72],[27,72]]]
};
function loadExample(value){if(!value)return;clear();remember('example');const chars=[...value],width=chars.length*85-30,origin=(640-width)/2;chars.forEach((char,i)=>{const glyph=vectorGlyphs[char];if(!glyph)return;for(const stroke of glyph){const pts=stroke.map(([x,y])=>[origin+i*85+x,190+y]);for(let k=0;k<pts.length;k++)draw([pts[k-1]||pts[k],pts[k]]);}});notice('Ví dụ nét vẽ đã sẵn sàng. Bấm Nhận diện & tính để chạy mô hình.');$('exampleSelect').value=value;}
$('exampleSelect').addEventListener('change',event=>loadExample(event.target.value));
updateHSV();setBlank(true);initModel();
