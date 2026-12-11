import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { CLASSES, safeEvalMath, beamSearchTop3, softmax, segmentCharacters, normalizeCharacter, mergeOverlappingComponents, MarkerTracker, StrokeRecorder } from '../core.js';

const fixtures = JSON.parse(readFileSync(new URL('./fixtures/python-parity.json', import.meta.url), 'utf8'));
function decodeCase(fixture) {
  const gray = new Uint8Array(fixture.width * fixture.height);
  let cursor = 0;
  for (const [value, count] of fixture.gray_rle) { gray.fill(value, cursor, cursor + count); cursor += count; }
  assert.equal(cursor, gray.length);
  return gray;
}

test('safe parser supports precedence, Unicode operators and friendly errors', () => {
  for (const [expression, expected] of [['25+14','39'],['12×8','96'],['8÷2','4'],['2+3*4','14'],['-(2+3)/2','-2.5'],['.1+.2','0.3'],['1:0','Error: Div by 0'],['','Empty'],['25+','Invalid Expression'],['01','Invalid Expression']]) assert.equal(safeEvalMath(expression), expected, expression);
});

test('safe parser rejects code, unsupported operators and resource abuse', () => {
  for (const expression of ['globalThis.alert(1)','constructor.constructor("return 1")()','2**4','8//2','2%1','[1]','True','1e20','1;2','('.repeat(40)+'1'+')'.repeat(40), '9'.repeat(110), '1+'.repeat(70)+'1']) assert.equal(safeEvalMath(expression), 'Invalid Expression', expression);
});

test('beam search matches exhaustive ranking of the best two per character', () => {
  const rows = [[.6,.35,.05],[.51,.49,0],[.9,.08,.02]], classes = ['0','1','2'];
  const exhaustive = [];
  for (let a=0;a<2;a++) for(let b=0;b<2;b++) for(let c=0;c<2;c++) exhaustive.push({expression:`${a}${b}${c}`,confidence:rows[0][a]*rows[1][b]*rows[2][c]});
  exhaustive.sort((a,b)=>b.confidence-a.confidence||a.expression.localeCompare(b.expression));
  const actual = beamSearchTop3(rows, classes);
  assert.deepEqual(actual.map(v=>v.expression),exhaustive.slice(0,3).map(v=>v.expression));
  actual.forEach((value,i)=>assert.ok(Math.abs(value.confidence-exhaustive[i].confidence)<1e-12));
  assert.throws(()=>beamSearchTop3([[NaN,0,0]],classes));
});

test('split components merge division dots and enforce strict overlap boundary', () => {
  assert.deepEqual(mergeOverlappingComponents([[20,10,10,5],[10,30,30,5],[20,50,10,5],[60,10,10,45]]),[[10,10,30,45],[60,10,10,45]]);
  assert.equal(mergeOverlappingComponents([[0,0,10,5],[5,20,10,5]]).length,2);
  assert.equal(segmentCharacters(new Uint8Array(10000).fill(255),100,100).length,0);
});

test('normalization preserves a minus and a vertical one', () => {
  const horizontal=normalizeCharacter(new Uint8Array(80*5).fill(255),80,5);
  const vertical=normalizeCharacter(new Uint8Array(5*80).fill(255),5,80);
  const bounds=image=>{let a=[28,28,-1,-1];for(let y=0;y<28;y++)for(let x=0;x<28;x++)if(image[y*28+x]){a=[Math.min(a[0],x),Math.min(a[1],y),Math.max(a[2],x),Math.max(a[3],y)];}return [a[2]-a[0]+1,a[3]-a[1]+1];};
  assert.ok(bounds(horizontal)[0]>4*bounds(horizontal)[1]);
  assert.ok(bounds(vertical)[1]>4*bounds(vertical)[0]);
});

for (const fixture of fixtures.cases) test(`JS segmentation matches Python fixture: ${fixture.kind} ${fixture.expression}`, () => {
  const segments = segmentCharacters(decodeCase(fixture),fixture.width,fixture.height);
  assert.deepEqual(segments.map(segment=>segment.box),fixture.segments.map(segment=>segment.box));
  for(let i=0;i<segments.length;i++) {
    const expected=Buffer.from(fixture.segments[i].image,'base64');
    const differences=segments[i].image.map((value,pixel)=>Math.abs(value-expected[pixel]));
    const maximum=Math.max(...differences), mean=differences.reduce((a,b)=>a+b,0)/784;
    // INTER_AREA/warpAffine quantization can differ by one intensity unit.
    assert.ok(maximum<=2 && mean<=.25,`pixel parity max=${maximum}, mean=${mean} for segment ${i}`);
  }
});

test('stroke pause and marker loss create separate strokes', () => {
  const recorder=new StrokeRecorder();
  assert.deepEqual(recorder.update([10,10],0),[[10,10],[10,10]]);
  recorder.update([20,20],.1);recorder.update(null,.2);recorder.update([30,30],.3);
  assert.equal(recorder.strokes.length,1);
  recorder.update(null,.7);assert.deepEqual(recorder.update([40,40],.8),[[40,40],[40,40]]);
  assert.equal(recorder.strokes.length,2);
  recorder.setPaused(true);assert.equal(recorder.update([50,50],.9),null);recorder.setPaused(false);recorder.update([60,60],1);
  assert.equal(recorder.strokes.length,3);
});

test('HSV tracker follows a blue dot, smooths movement and rejects a huge blue background', () => {
  const image=(cx,cy,radius,color=[0,80,255])=>{const data=new Uint8ClampedArray(160*120*4);for(let i=3;i<data.length;i+=4)data[i]=255;for(let y=0;y<120;y++)for(let x=0;x<160;x++)if((x-cx)**2+(y-cy)**2<=radius**2){const i=(y*160+x)*4;data.set([...color,255],i);}return {data,width:160,height:120};};
  const tracker=new MarkerTracker();assert.deepEqual(tracker.track(image(40,50,10)),[40,50]);
  const moved=tracker.track(image(60,50,10));assert.ok(moved[0]>40&&moved[0]<60);
  assert.equal(tracker.track(image(60,50,45)),null);
  assert.equal(tracker.track(image(60,50,10,[255,20,20])),null);
  assert.deepEqual(tracker.track(image(100,50,10)),[100,50]);
});

test('optimized tracker preserves binary morphology at image borders and across reused buffers', () => {
  // Reference kernel loop is deliberately independent of the unrolled hot path.
  const kernel=[[0,-2],[-2,-1],[-1,-1],[0,-1],[1,-1],[2,-1],[-2,0],[-1,0],[0,0],[1,0],[2,0],[-2,1],[-1,1],[0,1],[1,1],[2,1],[0,2]];
  const reference=(input,width,height,dilate)=>{
    const output=new Uint8Array(input.length);
    for(let y=0;y<height;y++)for(let x=0;x<width;x++){
      let value=dilate?0:255;
      for(const [dx,dy] of kernel){
        const xx=x+dx,yy=y+dy;
        const pixel=xx<0||xx>=width||yy<0||yy>=height?(dilate?0:255):input[yy*width+xx];
        value=dilate?Math.max(value,pixel):Math.min(value,pixel);
      }
      output[y*width+x]=value;
    }
    return output;
  };
  const tracker=new MarkerTracker({minArea:0,maxArea:1000000});
  let seed=20261211;
  for(const [width,height] of [[1,1],[2,8],[8,2],[5,5],[32,24],[24,32]])for(const kind of ['noise','full','empty']){
    let mask=new Uint8Array(width*height);
    const data=new Uint8ClampedArray(mask.length*4);
    for(let i=0;i<mask.length;i++){
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      mask[i]=kind==='full'||kind==='noise'&&(seed>>>24)>70?255:0;
      data.set(mask[i]?[0,80,255,255]:[0,0,0,255],i*4);
    }
    for(const dilate of [false,true,true,false])mask=reference(mask,width,height,dilate);
    tracker.track({data,width,height});
    assert.deepEqual(tracker.lastMask,mask,`${width}x${height} ${kind}`);
  }
});

test('fixture logits establish correct PyTorch prediction for all fixed examples',()=>{
  for(const fixture of fixtures.cases){const predictions=beamSearchTop3(fixture.pytorch_logits.map(softmax));assert.equal(predictions[0].expression,fixture.expression);assert.equal(safeEvalMath(predictions[0].expression),fixture.result);}
});
