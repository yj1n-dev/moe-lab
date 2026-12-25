// Optional browser regression. Build first, then run with Playwright installed.
const {chromium,webkit}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
(async()=>{
 const engine=process.env.BROWSER==='webkit'?webkit:chromium;
 const browser=await engine.launch({executablePath:process.env.BROWSER_PATH||undefined});
 try{
  const page=await browser.newPage();
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(process.argv[2]||pathToFileURL('dist/index.html').href,{timeout:60000});
  page.setDefaultTimeout(5000);
  async function select(selector,value){
   const element=await page.waitForSelector(selector);
   await element.selectOption(value);
   assert.equal(await element.evaluate(el=>el.isConnected&&el.value),value,selector+' detached during native menu event');
   assert.deepEqual(errors,[]);
  }
  async function switchModels(){
   for(const id of [1,2,3,0]){
    await select('#pick',String(id));
    assert.match(await page.innerText('.modelinfo'),new RegExp([93,61,43,78][id]+' 层'));
    const output=await page.innerText('#output');
    assert.doesNotMatch(output,/请检查配置|NaN|Infinity/);
    assert.match(output,/GiB/);
   }
  }
  await switchModels();
  await select('#param-placement','separate');
  assert.equal(await page.locator('#param-copies').count(),1);
  await select('#param-placement','shared');
  assert.equal(await page.locator('#param-copies').count(),0);
  await select('#param-algorithm','PPO');
  await select('#param-algorithm','GRPO');
  await select('#param-backend','mega');
  await select('#param-backend','fsdp');
  await page.click('[data-edit="fsdp"]');
  await switchModels();
  await page.click('.returnRL');
  await page.click('[data-edit="infer"]');
  await switchModels();
  await select('#param-weight','w4a8');
  await select('#param-weight','bf');
  await page.click('.returnRL');
  assert.deepEqual(errors,[]);
  console.log('Verified connected select controls, model changes, RL settings and navigation.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
