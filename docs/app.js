'use strict';
const $ = selector => document.querySelector(selector);
const fmt = x => Math.abs(x)<.005 ? '0.00' : x.toFixed(2);
const interval = s => fmt(grid[s.lo])+' to '+fmt(grid[s.hi]);
let test, running=false;

// Keep the trait axis aligned. Separate scales make information comparable across items.
function plot(el,label,values,top,height,color,stats,scale) {
  const width=el.clientWidth, left=44, right=width-14, base=height-30;
  const x = t => left+(right-left)*(t+4)/8;
  const y = v => base-(base-14)*v/top;
  const points = values.map((v,i) => x(grid[i]).toFixed(2)+','+y(v).toFixed(2));
  let svg='';
  for (const tick of [0,top/2,top]) {
    const value = scale==='percent' ? Math.round(tick*100)+'%' : +tick.toFixed(4);
    svg += `<path d="M${left} ${y(tick)}H${right}" stroke="#dbe4e3"/>
      <text x="${left-7}" y="${y(tick)+4}" text-anchor="end">${value}</text>`;
  }
  for (let t=-4;t<=4;t+=width<400?2:1) {
    svg+=`<text x="${x(t)}" y="${base+20}" text-anchor="middle">${t}</text>`;
  }
  if (stats) {
    const {lo,hi,mean}=stats;
    if (lo>=0) {
      svg+=`<polygon points="${x(grid[lo])},${base} ${points.slice(lo,hi+1).join(' ')} ${x(grid[hi])},${base}" fill="#bce6da"/>`;
      if (stats.custom) {
        for (const i of new Set([lo,hi])) {
          if (i===0 || i===grid.length-1) continue;
          svg+=`<path d="M${x(grid[i])} 12V${base}" stroke="currentColor" stroke-width="1.5"/>`;
        }
      }
    }
    svg+=`<path d="M${x(mean)} 8V${base}" stroke="#b94e21" stroke-width="2" stroke-dasharray="5 4"/>`;
  }
  svg+=`<polyline points="${points.join(' ')}" fill="none" stroke="currentColor" stroke-width="2.7" stroke-linejoin="round"/>`;
  return `<div class="plot ${color}"><b>${label}</b>
    <svg role="img" aria-label="${label} across trait levels from minus four to four" viewBox="0 0 ${width} ${height}">${svg}</svg></div>`;
}
const axis='<div class="axis"><small>Trait level (θ)</small></div>';
function curves(el,item) {
  el.innerHTML=`<div class="row"><h2>Item ${item.item_id}</h2><small>a = ${fmt(item.a)}　b = ${fmt(item.b)}　c = ${fmt(item.c)}</small></div>`
    + plot(el,'Probability of agreement · ICC',grid.map(t=>icc(t,item)),1,112,'teal',null,'percent')
    + plot(el,'Item information · IIC',grid.map(t=>iic(t,item)),.24,112,'rust')
    + axis + `<p class="caption">At θ = ${fmt(item.b)}, the probability of agreement is 50% and information peaks at ${iic(item.b,item).toFixed(3)}.</p>`;
}
function queryRange() {
  const mode=$('#mode').value, between=mode==='between', sd=$('#units').value==='sd';
  $('#second').hidden=!between;
  $('#lower').setAttribute('aria-label',between?'Lower bound':'Threshold');
  $('#scaleNote').textContent=sd ? 'Posterior SD = '+fmt(test.stats.sd) : 'Fixed scale, −4 to 4';
  const a=$('#lower').valueAsNumber, b=$('#upper').valueAsNumber;
  const result=$('#result');
  // Avoid moving a cutoff across zero through floating point noise in the prior mean.
  const convert=v=>sd ? Number((test.stats.mean + v*test.stats.sd).toFixed(12)) : v;
  const lower=convert(a), upper=convert(b);
  if (!Number.isFinite(lower) || (between && !Number.isFinite(upper))) {
    result.textContent=between?'Enter both bounds.':'Enter a threshold.';
    return null;
  }
  if (between && a>b) {
    result.textContent='The lower bound must come first.';
    return null;
  }
  const range=probability(test.weights,mode,lower,upper);
  const percent=range.mass*100;
  const display=range.lo<0?'0%':range.lo===0 && range.hi===grid.length-1?'100%':
    percent<.05?'<0.1%':percent>=99.95?'>99.9%':percent.toFixed(1)+'%';
  const bound=v=>sd?String(+v.toFixed(3)):String(v);
  const condition=between?`${bound(lower)} ≤ θ ≤ ${bound(upper)}`:
    `θ ${mode==='above'?'>':'<'} ${bound(lower)}`;
  result.replaceChildren(document.createElement('b'),document.createTextNode('P('+condition+')'));
  result.firstChild.textContent=display;
  return range;
}
function distribution(el,preview) {
  const s=test.stats;
  const density=test.weights.map(w=>w/.01);
  const top=Math.ceil(Math.max(...density)*10)/10;
  const custom=!preview && !$('#query').hidden;
  const range=custom?queryRange():s;
  const shading=custom?{...s,lo:range?.lo??-1,hi:range?.hi??-1,custom}:s;
  const metrics=`
    <div class="metrics"><div><small>Mean θ</small><b>${fmt(s.mean)}</b></div>
    <div><small>95% credible interval</small><b>${interval(s)}</b></div></div>`;
  if (!preview) $('#estimates').innerHTML=metrics;
  const caption=custom ? (!range?'':range.lo<0?'No grid points match this condition.':
    'Shading shows your selection.'+($('#units').value==='sd'?' The displayed θ cutoffs are rounded.':'')) :
    `The shaded area covers the middle 95% of the ${preview?'prior':'posterior'} distribution.`;
  el.innerHTML=(preview?'<h2>Prior distribution</h2>'+metrics:'')
    + plot(el,preview?'Prior density':'Posterior density',density,top,preview?200:192,'teal',shading)
    + axis + `<p class="caption">The <strong class="rust">dashed line</strong> marks the mean. ${caption}</p>`;
}
function expandQuery(open) {
  $('#query').hidden=!open;
  $('#explore').setAttribute('aria-expanded',open);
  $('#explore').textContent=open?'Show 95% interval':'Find probability';
}
$('#explore').onclick=()=>{
  expandQuery($('#query').hidden);
  distribution($('#density'),false);
};
$('#query').oninput=()=>distribution($('#density'),false);
function draw() {
  if (!$('#bank').hidden) curves($('#bankChart'),items[$('#select').selectedIndex]);
  if ($('#test').hidden) return;
  if (running) {
    curves($('#curves'),test.item);
    distribution($('#density'),false);
  } else distribution($('#preview'),true);
}
function refresh() {
  const n=test.answers.length;
  $('#progress').textContent=test.done?'24 of 24 answered':`Question ${n+1} of 24 · ${test.item.item_id}`;
  $('#priorName').textContent=test.normal?'Normal prior':'Flat prior';
  $('progress').value=n;
  $('#question').textContent=test.done?'Test complete. You’ve answered all 24 questions.':test.item.text;
  $('.actions').hidden=test.done;
  $('#reset').textContent=test.done?'Restart':'Reset test';
  $('details').hidden=!n;
  $('#history').innerHTML='<table><thead><tr><th>Item</th><th>Response</th><th>Mean θ</th><th>95% interval</th></tr></thead><tbody>'
    +test.answers.map(({item,agree,stats})=>`<tr><td>${item.item_id}</td><td>${agree?'Agree':'Disagree'}</td><td>${fmt(stats.mean)}</td><td>${interval(stats)}</td></tr>`).join('')+'</tbody></table>';
  draw();
}
function setup() {
  running=false;
  expandQuery(false);
  $('#mode').value='above';
  $('#units').value='theta';
  $('#lower').value='1';
  $('#upper').value='2';
  test=new Test($('#normal').checked);
  $('#setup').hidden=false;
  $('#active').hidden=true;
  $('details').open=false;
  draw();
}
$('#setup').onchange=setup;
$('#start').onclick=()=>{
  running=true;
  $('#setup').hidden=true;
  $('#active').hidden=false;
  refresh();
  $('#question').focus({preventScroll:true});
  $('.question').scrollIntoView({block:'nearest'});
};
$('#reset').onclick=()=>{
  setup();
  $('input:checked').focus();
};
for (const id of ['agree','disagree']) {
  $('#'+id).onclick=()=>{
    test.answer(id==='agree');
    refresh();
    if (test.done) $('#reset').focus();
  };
}

let sortKey='item_id', direction=1;
function populate() {
  const rows=items.slice().sort((a,b)=>{
    const x=a[sortKey],y=b[sortKey];
    return direction*(typeof x==='number'?x-y:x.localeCompare(y,'en',{numeric:true}));
  });
  $('#pool tbody').innerHTML=rows.map(i=>`<tr data-id="${i.item_id}"><td><button>${i.item_id}</button></td><td>${fmt(i.a)}</td><td>${fmt(i.b)}</td><td>${fmt(i.c)}</td><td>${i.text}</td></tr>`).join('');
  selectItem();
}
function selectItem() {
  const item=items[$('#select').selectedIndex];
  $('#itemText').textContent=item.text;
  document.querySelectorAll('#pool tbody tr').forEach(row=>row.setAttribute('aria-selected',row.dataset.id===item.item_id));
  draw();
  revealItem();
}
function revealItem() {
  if ($('#bank').hidden) return;
  const box=$('.scroll');
  // Keep the bottom row in view on shorter desktop screens without scrolling the page.
  const available=window.innerHeight-box.getBoundingClientRect().top-window.scrollY-24;
  box.style.maxHeight=matchMedia('(min-width:851px)').matches ?
    Math.min(490,Math.max(220,available))+'px' : '';
  const row=$('#pool tr[aria-selected=true]').getBoundingClientRect();
  const top=$('#pool th').getBoundingClientRect().bottom;
  const bottom=box.getBoundingClientRect().bottom;
  if (row.top<top || row.bottom>bottom) {
    box.scrollTop+=(row.top+row.bottom-top-bottom)/2;
  }
}
$('#select').innerHTML=items.map(i=>'<option>'+i.item_id+'</option>').join('');
$('#select').onchange=selectItem;
$('#pool tbody').onclick=e=>{
  const row=e.target.closest('tr');
  if (!row) return;
  $('#select').value=row.dataset.id;
  selectItem();
  if (matchMedia('(max-width:850px)').matches) $('#select').closest('section').scrollIntoView();
};
document.querySelectorAll('th button').forEach((button,index)=>{
  button.onclick=()=>{
    const key=['item_id','a','b','c','text'][index];
    direction=sortKey===key?-direction:1;
    sortKey=key;
    document.querySelectorAll('#pool th').forEach(th=>th.removeAttribute('aria-sort'));
    button.parentElement.setAttribute('aria-sort',direction===1?'ascending':'descending');
    populate();
  };
});
document.querySelectorAll('[data-panel]').forEach(button=>{
  button.onclick=()=>{
    document.querySelectorAll('[data-panel]').forEach(tab=>{
      tab.setAttribute('aria-pressed',tab===button);
      $('#'+tab.dataset.panel).hidden=tab!==button;
    });
    draw();
    revealItem();
  };
});
window.addEventListener('resize',()=>{ draw(); revealItem(); });
setup();
populate();
