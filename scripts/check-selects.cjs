// Optional browser regression. Build first, then run with Playwright installed.
// BROWSER=webkit runs WebKit; pass a URL (or default dist/index.html) as argv[2].
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
let playwright;
try{playwright=require('playwright')}catch{playwright=require('playwright-core')}

(async()=>{
 const engine=process.env.BROWSER==='webkit'?playwright.webkit:playwright.chromium;
 const browser=await engine.launch({executablePath:process.env.BROWSER_PATH||undefined});
 try{
  const page=await browser.newPage();
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('crash',()=>errors.push('page crashed'));
  await page.goto(process.argv[2]||pathToFileURL('dist/index.html').href,{timeout:60000});
  page.setDefaultTimeout(5000);

  async function select(selector,value){
   const element=await page.waitForSelector(selector);
   await element.selectOption(value);
   assert.equal(await element.evaluate(el=>el.isConnected&&el.value),String(value),selector+' detached or wrong value');
   await page.waitForTimeout(80);
   assert.equal(await element.evaluate((el,args)=>el.isConnected&&el.value===String(args.value)&&document.querySelector(args.sel)===el,{sel:selector,value}),true,selector+' node was replaced after '+value);
   assert.deepEqual(errors,[]);
  }

  // Simulate WebKit native menu events: DOM must stay completely untouched
  // synchronously inside the event dispatch, and updates land in a later task.
  async function dispatchNativeLike(selector,eventType,value){
   const syncSnapshot=await page.evaluate(({selector,eventType,value})=>{
    const el=document.querySelector(selector);
    window.__activeSelectRef=el;
    window.__activeSelectValue=String(value);
    el.value=String(value);
    const pick=document.getElementById('pick');
    const pickOptions=[...pick.options];
    const inputs=document.getElementById('inputs');
    const beforeHTML=inputs.innerHTML;
    const parent=pick.parentNode,prev=pick.previousSibling,next=pick.nextSibling;
    el.dispatchEvent(new Event(eventType,{bubbles:true}));
    const intactSync=inputs.innerHTML===beforeHTML&&document.getElementById('pick')===pick&&
     pick.parentNode===parent&&pick.previousSibling===prev&&pick.nextSibling===next&&
     [...pick.options].every((o,i)=>o===pickOptions[i]);
    return {intactSync,connected:pick.isConnected};
   },{selector,eventType,value});
   assert.equal(syncSnapshot.intactSync,true,selector+' mutated DOM synchronously during '+eventType);
   assert.equal(syncSnapshot.connected,true,'#pick disconnected during '+eventType);
   await page.waitForTimeout(80);
   assert.equal(await page.evaluate(sel=>{
    const el=document.querySelector(sel);
    return el===window.__activeSelectRef&&el.isConnected&&el.value===window.__activeSelectValue;
   },selector),true,selector+' node was detached/replaced after deferred render');
   assert.deepEqual(errors,[]);
  }

  async function switchModels(){
   // Capture stable references once: #pick and its options must never be replaced.
   await page.evaluate(()=>{
    window.__pickRef=document.getElementById('pick');
    window.__optionRefs=[...document.getElementById('pick').options];
   });
   for(const id of [1,2,3,0]){
    await dispatchNativeLike('#pick','change',id);
    assert.equal(await page.evaluate(()=>
     document.getElementById('pick')===window.__pickRef&&
     [...document.getElementById('pick').options].every((o,i)=>o===window.__optionRefs[i])
    ),true,'#pick or option nodes were replaced for model '+id);
    assert.match(await page.innerText('.modelinfo'),new RegExp([93,61,43,78][id]+' 层'));
    const output=await page.innerText('#output');
    assert.doesNotMatch(output,/请检查配置|NaN|Infinity/);
    assert.match(output,/GiB/);
    await select('#pick',String(id));
   }
   // Rapid back-to-back changes coalesce to the latest model without errors.
   await page.evaluate(()=>{
    const pick=document.getElementById('pick');
    for(const v of ['1','2','0','3','0']){pick.value=v;pick.dispatchEvent(new Event('change',{bubbles:true}))}
   });
   await page.waitForTimeout(120);
   assert.equal(await page.evaluate(()=>document.getElementById('pick')===window.__pickRef),true);
   assert.match(await page.innerText('.modelinfo'),/93 层/);
  }

  await switchModels();
  // Other native select dropdowns must not rebuild #inputs synchronously either.
  await dispatchNativeLike('#param-placement','input','separate');
  assert.equal(await page.locator('#param-copies').count(),1);
  await dispatchNativeLike('#param-placement','input','shared');
  assert.equal(await page.locator('#param-copies').count(),0);
  await dispatchNativeLike('#param-algorithm','input','PPO');
  await dispatchNativeLike('#param-algorithm','input','GRPO');
  await dispatchNativeLike('#param-backend','input','mega');
  await dispatchNativeLike('#param-backend','input','fsdp');
  await page.click('[data-edit="fsdp"]');
  await switchModels();
  await page.click('.returnRL');
  await page.click('[data-edit="infer"]');
  await switchModels();
  await select('#param-weight','w4a8');
  await select('#param-weight','bf');
  await page.click('.returnRL');
  await switchModels();
  assert.deepEqual(errors,[]);
  console.log('Verified native-like zero-sync-DOM select events, stable #pick identity, model switching and navigation.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
