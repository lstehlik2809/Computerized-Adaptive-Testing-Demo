'use strict';
const grid = Array.from({length:801}, (_,i) => -4 + i * .01);

function icc(theta,{a,b,c}) {
  return c + (1-c) / (1 + Math.exp(-a * (theta-b)));
}
function iic(theta,item) {
  const {a,b,c} = item;
  const p = icc(theta,item);
  const e = Math.exp(-a * (theta-b));
  const derivative = (1-c) * a * e / (1+e)**2;
  return derivative**2 / (p * (1-p));
}
function normalize(weights) {
  const total = weights.reduce((s,w) => s+w,0);
  return weights.map(w => w/total);
}
function estimate(weights) {
  let mean=0, sum=0, lo, hi;
  grid.forEach((theta,i) => {
    mean += theta*weights[i];
    sum += weights[i];
    if (sum >= .025 && lo === undefined) lo=i;
    if (sum >= .975 && hi === undefined) hi=i;
  });
  mean /= sum;
  const variance = weights.reduce((s,w,i) => s+w*(grid[i]-mean)**2,0)/sum;
  return {mean,lo,hi,sd:Math.sqrt(variance)};
}

class Test {
  constructor(normal) {
    this.normal = normal;
    this.weights = normalize(grid.map(t => normal ? Math.exp(-.5*t*t) : 1));
    this.answers = [];
    this.stats = estimate(this.weights);
    this.selectNext();
  }
  get done() { return this.answers.length === items.length; }
  selectNext() {
    // Keep the last item's curves visible when the pool runs out.
    if (this.done) return;
    let best = -Infinity;
    for (const item of items) {
      if (this.answers.some(r => r.item === item)) continue;
      const info = iic(this.stats.mean,item);
      if (info > best) {
        this.item = item;
        best = info;
      }
    }
  }
  answer(agree) {
    if (this.done) return;
    const item = this.item;
    this.weights = normalize(this.weights.map((w,i) => {
      const p = icc(grid[i],item);
      return w * (agree ? p : 1-p);
    }));
    this.stats = estimate(this.weights);
    this.answers.push({item,agree,stats:this.stats});
    this.selectNext();
  }
}
