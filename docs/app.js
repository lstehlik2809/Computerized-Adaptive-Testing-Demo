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
    svg+=`<polygon points="${x(grid[lo])},${base} ${points.slice(lo,hi+1).join(' ')} ${x(grid[hi])},${base}" fill="#bce6da"/>
      <path d="M${x(mean)} 8V${base}" stroke="#b94e21" stroke-width="2" stroke-dasharray="5 4"/>`;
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
function distribution(el,preview) {
  const s=test.stats;
  const density=test.weights.map(w=>w/.01);
  const top=Math.ceil(Math.max(...density)*10)/10;
  el.innerHTML=`<h2>${preview?'Prior distribution':'Current estimate'}</h2>
    <div class="metrics"><div><small>Mean θ</small><b>${fmt(s.mean)}</b></div>
    <div><small>95% credible interval</small><b>${interval(s)}</b></div></div>`
    + plot(el,preview?'Prior density':'Posterior density',density,top,preview?200:192,'teal',s)
    + axis + `<p class="caption">The <strong class="rust">dashed line</strong> marks the mean. The shaded area covers the middle 95% of the ${preview?'prior':'posterior'} distribution.</p>`;
}
function draw() {
  if (!$('#bank').hidden) curves($('#bankChart'),items[$('#select').selectedIndex]);
  if ($('#test').hidden) return;
  if (running) {
    curves($('#curves'),test.item);
    distribution($('#posterior'),false);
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
    $('.scroll').scrollTop=0;
  };
});
document.querySelectorAll('[data-panel]').forEach(button=>{
  button.onclick=()=>{
    document.querySelectorAll('[data-panel]').forEach(tab=>{
      tab.setAttribute('aria-pressed',tab===button);
      $('#'+tab.dataset.panel).hidden=tab!==button;
    });
    draw();
  };
});
window.addEventListener('resize',draw);
setup();
populate();
