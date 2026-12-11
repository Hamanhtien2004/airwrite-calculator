import assert from 'node:assert/strict';
import test from 'node:test';
import {HandGestureController, classifyHandPose} from '../hand-gesture.js';

function openHand() {
  return [
    [.50,.80], [.39,.72], [.32,.63], [.27,.54], [.23,.47],
    [.40,.59], [.39,.45], [.39,.34], [.39,.25],
    [.49,.56], [.49,.39], [.49,.27], [.49,.18],
    [.58,.58], [.59,.42], [.60,.31], [.61,.23],
    [.66,.63], [.70,.51], [.72,.42], [.74,.35],
  ].map(([x,y]) => ({x,y,z:0}));
}
function fist() {
  const points = openHand();
  for (const mcp of [5,9,13,17]) {
    const {x,y} = points[mcp];
    points[mcp+1] = {x,y:y-.11,z:0};
    points[mcp+2] = {x:x+.005,y:y-.02,z:-.08};
    points[mcp+3] = {x:x+.01,y:y+.06,z:-.05};
  }
  points[2]={x:.38,y:.66,z:0};
  points[3]={x:.44,y:.60,z:-.04};
  points[4]={x:.52,y:.59,z:-.04};
  return points;
}
function pointing() {
  const points = fist(), open = openHand();
  for (let i=5;i<=8;i++) points[i]=open[i];
  return points;
}
function victory() {
  const points = pointing(), open = openHand();
  for (let i=9;i<=12;i++) points[i]=open[i];
  return points;
}
function thumbsUp() {
  const points = fist();
  points[2]={x:.35,y:.57,z:0};
  points[3]={x:.32,y:.44,z:0};
  points[4]={x:.30,y:.34,z:0};
  return points;
}
function moved(points, dx, dy=0) {
  return points.map(point => ({...point,x:point.x+dx,y:point.y+dy}));
}
function ready(controller, points=pointing(), start=0) {
  assert.equal(controller.update(points,start,{armed:true}).drawing,false);
  return controller.update(points,start+80,{armed:true});
}
function hold(controller, points, start, end, options={armed:true}) {
  const results=[];
  for(let t=start;t<=end;t+=30) results.push(controller.update(points,t,options));
  return results;
}

test('index-only pointing draws; open palm, victory and thumbs up hover', () => {
  assert.equal(classifyHandPose(pointing()),'point');
  assert.equal(classifyHandPose(fist()),'fist');
  for (const pose of [openHand(),victory(),thumbsUp()]) {
    assert.equal(classifyHandPose(pose),'hover');
    const controller=new HandGestureController();
    for (const result of hold(controller,pose,0,900)) {
      assert.equal(result.drawing,false);
      assert.equal(result.submit,false);
    }
  }
  assert.equal(ready(new HandGestureController()).drawing,true);
});

test('writing requires arming and a stable index pose; other poses stop ink immediately', () => {
  const controller=new HandGestureController();
  for (const result of hold(controller,pointing(),0,300,{armed:false})) assert.equal(result.drawing,false);
  assert.equal(controller.update(pointing(),350,{armed:true}).state,'stabilizing');
  assert.equal(controller.update(pointing(),429,{armed:true}).drawing,false);
  assert.equal(controller.update(pointing(),430,{armed:true}).drawing,true);
  assert.equal(controller.update(openHand(),450,{armed:true}).drawing,false);
  assert.equal(controller.update(pointing(),470,{armed:true}).drawing,false);
  assert.equal(controller.update(pointing(),550,{armed:true}).drawing,true);
  assert.equal(controller.update(fist(),570,{armed:true}).drawing,false);
});

test('a deliberate closed fist submits once after 450ms and never draws', () => {
  const controller=new HandGestureController();
  assert.equal(ready(controller).drawing,true);
  const results=hold(controller,fist(),110,2000);
  assert.ok(results.every(result=>!result.drawing));
  assert.equal(results.filter(result=>result.submit).length,1);
  assert.equal(results.findIndex(result=>result.submit),15);
  assert.equal(results[0].state,'fist');
  assert.equal(results.at(-1).state,'submitted');
  assert.equal(results.at(-1).fistProgress,1);
});

test('opening the index again starts the next drawing and rearms a second fist command', () => {
  const controller=new HandGestureController();
  assert.equal(hold(controller,fist(),0,600).filter(result=>result.submit).length,1);
  const resumed=hold(controller,pointing(),630,870);
  assert.equal(resumed[0].drawing,false);
  assert.equal(resumed.at(-1).drawing,true);
  assert.equal(hold(controller,fist(),900,1500).filter(result=>result.submit).length,1);
});

test('brief accidental finger curls and one-frame release cannot trigger extra commands', () => {
  const controller=new HandGestureController();
  assert.equal(hold(controller,fist(),0,300).some(result=>result.submit),false);
  controller.update(openHand(),330,{armed:true});
  assert.equal(hold(controller,fist(),360,660).some(result=>result.submit),false);
  assert.equal(hold(controller,fist(),690,900).filter(result=>result.submit).length,1);
  controller.update(openHand(),930,{armed:true});
  assert.equal(hold(controller,fist(),960,1800).some(result=>result.submit),false);
});

test('a lost hand stops ink and must stabilize again; tracking loss never completes a command', () => {
  const controller=new HandGestureController();
  assert.equal(ready(controller).drawing,true);
  const lost=controller.update([],100,{armed:true});
  assert.deepEqual(lost,{point:null,drawing:false,state:'no-hand',pose:'no-hand',landmarks:null,submit:false,fistProgress:0});
  assert.equal(controller.update(pointing(),120,{armed:true}).drawing,false);
  assert.equal(controller.update(pointing(),200,{armed:true}).drawing,true);
  controller.update(fist(),230,{armed:true});
  controller.update([],600,{armed:true});
  assert.equal(controller.update(fist(),630,{armed:true}).submit,false);
});

test('held fist cannot submit twice after missing detections, pauses or slow frames', () => {
  const controller=new HandGestureController();
  assert.equal(hold(controller,fist(),0,600).filter(result=>result.submit).length,1);
  controller.update([],630,{armed:true});
  assert.equal(hold(controller,fist(),660,1200).some(result=>result.submit),false);
  controller.update(fist(),1230,{armed:true,paused:true});
  assert.equal(hold(controller,fist(),1260,1800).some(result=>result.submit),false);
  assert.equal(hold(controller,fist(),3000,3600).some(result=>result.submit),false);
});

test('manual pause and disarm block both ink and completion, retaining no pending hold', () => {
  for (const options of [{armed:true,paused:true},{armed:false}]) {
    const controller=new HandGestureController();
    assert.equal(ready(controller).drawing,true);
    assert.equal(controller.update(pointing(),100,options).drawing,false);
    assert.equal(controller.update(pointing(),120,{armed:true}).drawing,false);
    assert.equal(controller.update(pointing(),200,{armed:true}).drawing,true);
    assert.equal(hold(controller,fist(),230,900,options).some(result=>result.submit),false);
    assert.equal(controller.update(fist(),930,{armed:true}).submit,false);
    assert.equal(hold(controller,fist(),960,1410).filter(result=>result.submit).length,1);
  }
});

test('position smoothing follows the index tip, while large jumps break continuity', () => {
  const controller=new HandGestureController();
  assert.equal(ready(controller).drawing,true);
  const follow=controller.update(moved(pointing(),.04),100,{armed:true});
  assert.equal(follow.drawing,true);
  assert.ok(Math.abs(follow.point[0]-.41)<1e-12);
  const jump=controller.update(moved(pointing(),.24),120,{armed:true});
  assert.equal(jump.drawing,false);
  assert.equal(jump.state,'stabilizing');
  assert.ok(Math.abs(jump.point[0]-.63)<1e-12);
  assert.equal(controller.update(moved(pointing(),.24),200,{armed:true}).drawing,true);
});

test('stale or non-monotonic timestamps cancel a pending hold and old stroke', () => {
  const controller=new HandGestureController();
  assert.equal(ready(controller).drawing,true);
  assert.equal(controller.update(pointing(),500,{armed:true}).drawing,false);
  assert.equal(controller.update(pointing(),580,{armed:true}).drawing,true);
  assert.equal(controller.update(pointing(),580,{armed:true}).drawing,false);
  assert.equal(controller.update(pointing(),560,{armed:true}).drawing,false);
  assert.equal(controller.update(pointing(),640,{armed:true}).drawing,true);
  const fistController=new HandGestureController();
  hold(fistController,fist(),0,300);
  assert.equal(fistController.update(fist(),900,{armed:true}).submit,false);
});

test('invalid and collapsed landmarks or low presence confidence fail closed', () => {
  const invalid=[null,[],openHand().slice(0,20)];
  for (const value of [NaN,Infinity,-.3,1.3]) {
    const points=pointing();points[8].x=value;invalid.push(points);
  }
  const invalidZ=pointing();invalidZ[1].z=NaN;invalid.push(invalidZ);
  invalid.push(openHand().map(()=>({x:.5,y:.5})));
  for (const points of invalid) {
    const controller=new HandGestureController();ready(controller);
    const result=controller.update(points,100,{armed:true});
    assert.equal(result.drawing,false);assert.equal(result.submit,false);
    assert.equal(result.point,null);assert.equal(result.state,'no-hand');
  }
  for (const confidence of [.2,NaN,Infinity,1.1]) {
    assert.equal(new HandGestureController().update(pointing(),100,{armed:true,confidence}).point,null);
  }
  assert.equal(new HandGestureController().update(pointing(),NaN,{armed:true}).point,null);
});

test('pose geometry is independent of image-plane rotation, scale and mirroring', () => {
  const rotate=points=>points.map(({x,y,z})=>({x:.5-(y-.5)/(4/3),y:.5+(x-.5)*(4/3),z}));
  const smaller=points=>points.map(({x,y,z})=>({x:.5+(x-.5)*.6,y:.5+(y-.5)*.6,z:z*.6}));
  const mirror=points=>points.map(({x,y,z})=>({x:1-x,y,z}));
  for(const transform of[rotate,smaller,mirror]) {
    assert.equal(classifyHandPose(transform(pointing())),'point');
    assert.equal(classifyHandPose(transform(fist())),'fist');
    assert.equal(classifyHandPose(transform(openHand())),'hover');
    assert.equal(classifyHandPose(transform(victory())),'hover');
    assert.equal(classifyHandPose(transform(thumbsUp())),'hover');
    assert.equal(ready(new HandGestureController(),transform(pointing())).drawing,true);
  }
});

test('explicit reset starts a new session; gesture options reject invalid values', () => {
  const controller=new HandGestureController();
  hold(controller,fist(),0,600);controller.reset();
  assert.equal(hold(controller,fist(),630,1230).filter(result=>result.submit).length,1);
  for(const options of[{stableMs:-1},{fistHoldMs:0},{releaseMs:0},{maxGapMs:0},{alpha:0},{maxJump:NaN},{minConfidence:2},{aspectRatio:0}]) {
    assert.throws(()=>new HandGestureController(options),RangeError);
  }
});

test('real MediaPipe outputs distinguish index, fist, open palm, thumbs up and victory', async () => {
  const {readFile}=await import('node:fs/promises');
  const fixtures=JSON.parse(await readFile(new URL('fixtures/real-hand-landmarks.json',import.meta.url),'utf8'));
  assert.equal(fixtures.poses.length,5);
  for(const {name,landmarks,expected} of fixtures.poses) {
    const points=landmarks.map(([x,y,z])=>({x,y,z}));
    assert.equal(classifyHandPose(points),expected,name);
    const mirrored=points.map(({x,y,z})=>({x:1-x,y,z}));
    assert.equal(classifyHandPose(mirrored),expected,`${name} mirrored`);
    const controller=new HandGestureController();
    const results=hold(controller,points,0,900);
    assert.equal(results.some(result=>result.drawing),expected==='point',name);
    assert.equal(results.filter(result=>result.submit).length,expected==='fist'?1:0,name);
  }
});

test('real point/fist landmarks support two consecutive commands with a held-fist latch', async () => {
  const {readFile}=await import('node:fs/promises');
  const fixtures=JSON.parse(await readFile(new URL('fixtures/real-hand-landmarks.json',import.meta.url),'utf8'));
  const pose=name=>fixtures.poses.find(value=>value.name===name).landmarks.map(([x,y,z])=>({x,y,z}));
  const controller=new HandGestureController(),point=pose('pointing_up'),closed=pose('fist');
  assert.equal(hold(controller,point,0,240).at(-1).drawing,true);
  assert.equal(hold(controller,closed,270,1470).filter(result=>result.submit).length,1);
  controller.update([],1500,{armed:true});
  assert.equal(hold(controller,closed,1530,2130).some(result=>result.submit),false);
  assert.equal(hold(controller,point,2160,2400).at(-1).drawing,true);
  assert.equal(hold(controller,closed,2430,3030).filter(result=>result.submit).length,1);
});
