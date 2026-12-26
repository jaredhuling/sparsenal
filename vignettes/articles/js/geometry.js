/* Unit balls that can be rotated, with the projection of a least squares estimate onto the ball. Runs in a browser and, for testing, in node. */
const GEO=(function(){
const TAU=Math.PI*2,nrm=(...a)=>Math.sqrt(a.reduce((s,v)=>s+v*v,0));
/* each penalty: P = value, prox(z,l) = minimizer of |z-b|^2/2 + l P(b), computed from its dual so that zeros and equalities are exact */
function dualGroups(z,l,rows){/* P(b)=sum_g |D_g b|; block coordinate ascent on the dual */
 const u=rows.map(g=>g.map(()=>0));const D=(r,b)=>r.reduce((s,c,j)=>s+c*b[j],0);let b=z.slice();const act=rows.map(()=>true);
 for(let it=0;it<4000;it++){let ch=0;rows.forEach((g,k)=>{const q=g.map(r=>r.reduce((s,c)=>s+c*c,0));
  if(g.length==1){const r=g[0],t=u[k][0]+D(r,b)/q[0],n=Math.max(-l,Math.min(l,t)),d=n-u[k][0];act[k]=Math.abs(t)>l+1e-12;r.forEach((c,j)=>b[j]-=c*d);u[k][0]=n;ch=Math.max(ch,Math.abs(d))}
  else{const t=g.map((r,i)=>u[k][i]+D(r,b)/q[i]),m=nrm(...t),f=m>l?l/m:1;act[k]=m>l+1e-12;g.forEach((r,i)=>{const n=t[i]*f,d=n-u[k][i];r.forEach((c,j)=>b[j]-=c*d);u[k][i]=n;ch=Math.max(ch,Math.abs(d))})}});if(ch<1e-13)break}
 rows.forEach((g,k)=>{const v=nrm(...g.map(r=>D(r,b)));if(v<1e-6)act[k]=false});return{b,zero:act.map(a=>!a)}}
const I=[[1,0,0],[0,1,0],[0,0,1]];
const latP=a=>{const f=s=>nrm(a[0],s)+nrm(a[1]-s,a[2]);let lo=Math.min(0,a[1]),hi=Math.max(0,a[1]);const g=(Math.sqrt(5)-1)/2;for(let i=0;i<60;i++){const c=hi-g*(hi-lo),d=lo+g*(hi-lo);if(f(c)<f(d))hi=d;else lo=c}return f((lo+hi)/2)};
function latProx(z,l){/* z minus its projection onto {|v_12|<=l, |v_23|<=l}: v=(z1/(1+a), z2/(1+a+c), z3/(1+c)) */
 const n1=(a,c)=>nrm(z[0]/(1+a),z[1]/(1+a+c)),n2=(a,c)=>nrm(z[2]/(1+c),z[1]/(1+a+c));const sol=f=>{if(f(0)<=l)return 0;let lo=0,hi=1;while(f(hi)>l)hi*=2;for(let i=0;i<60;i++){const m=(lo+hi)/2;f(m)>l?lo=m:hi=m}return hi};
 let a=0,c=0;for(let i=0;i<400;i++){const a0=a,c0=c;a=sol(t=>n1(t,c));c=sol(t=>n2(a,t));if(Math.abs(a-a0)+Math.abs(c-c0)<1e-13)break}
 if(a<1e-7)a=0;if(c<1e-7)c=0;return{b:[z[0]*a/(1+a),z[1]*(a+c)/(1+a+c),z[2]*c/(1+c)],zero:[a==0,a==0&&c==0,c==0]}}
const nzset=(b,e)=>[0,1,2].filter(j=>Math.abs(b[j])>(e||1e-5)).map(j=>j+1);
const setlab=b=>{const s=nzset(b);return s.length?'{'+s.join(', ')+'}':'none'};
const grp=rows=>({P:b=>rows.reduce((s,g)=>s+nrm(...g.map(r=>r.reduce((t,c,j)=>t+c*b[j],0))),0),prox:(z,l)=>dualGroups(z,l,rows)});
const circ=(f)=>Array.from({length:97},(_,i)=>f(i/96*TAU));
const M={
'Lasso':{...grp([[I[0]],[I[1]],[I[2]]]),lab:setlab,feat:[0,1,2].map(j=>circ(t=>{const v=[0,0,0],a=(j+1)%3,b=(j+2)%3,s=Math.abs(Math.cos(t))+Math.abs(Math.sin(t));v[a]=Math.cos(t)/s;v[b]=Math.sin(t)/s;return v})),pts:[0,1,2].flatMap(j=>[1,-1].map(s=>I[j].map(v=>v*s)))},
'Group lasso {1,2}, {3}':{...grp([[I[0],I[1]],[I[2]]]),lab:setlab,feat:[circ(t=>[Math.cos(t),Math.sin(t),0])],pts:[[0,0,1],[0,0,-1]]},
'Direct {1,2}, {2,3}':{...grp([[I[0],I[1]],[I[1],I[2]]]),lab:setlab,feat:[],pts:[[0,0,1],[0,0,-1],[1,0,0],[-1,0,0]]},
'Latent {1,2}, {2,3}':{P:latP,prox:latProx,lab:setlab,feat:[circ(t=>[Math.cos(t),Math.sin(t),0]),circ(t=>[0,Math.cos(t),Math.sin(t)])],pts:[]}};
const d1=[-1,1,0],d2=[0,-1,1];
const eq=b=>{const a=Math.abs(b[1]-b[0])<1e-5,c=Math.abs(b[2]-b[1])<1e-5;return a&&c?'all three equal':a?'β₁ = β₂':c?'β₂ = β₃':'all different'};
/* fused lasso: v=b2-b1, w=b3-b2, m=mean */
const fb=(v,w,m)=>[m-(2*v+w)/3,m+(v-w)/3,m+(v+2*w)/3],H=1.25;
const F={'Fused lasso':{...grp([[d1],[d2]]),lab:eq,prism:true,feat:[[1,0],[-1,0],[0,1],[0,-1]].map(p=>[fb(p[0],p[1],-H),fb(p[0],p[1],H)]),pts:[]}};
function project(p,z){if(p.P(z)<=1)return{b:z.slice(),in:true};let lo=0,hi=1;while(p.P(p.prox(z,hi).b)>1)hi*=2;for(let i=0;i<46;i++){const m=(lo+hi)/2;p.P(p.prox(z,m).b)>1?lo=m:hi=m}return p.prox(z,hi)}
function mesh(p){const Q=[];if(p.prism){const c=[[1,0],[0,1],[-1,0],[0,-1]],n=14,h=12;for(let k=0;k<4;k++)for(let i=0;i<n;i++)for(let j=0;j<h;j++){const q=(s,t)=>{const a=c[k],b=c[(k+1)%4];return fb(a[0]+(b[0]-a[0])*s,a[1]+(b[1]-a[1])*s,-H+2*H*t)};Q.push([q(i/n,j/h),q((i+1)/n,j/h),q((i+1)/n,(j+1)/h),q(i/n,(j+1)/h)])}return Q}
 const A=64,B=32,f=(i,j)=>{const t=i/A*TAU,s=-Math.PI/2+j/B*Math.PI,u=[Math.cos(s)*Math.cos(t),Math.sin(s),Math.cos(s)*Math.sin(t)],v=p.P(u);return u.map(x=>x/v)};
 for(let i=0;i<A;i++)for(let j=0;j<B;j++)Q.push([f(i,j),f(i+1,j),f(i+1,j+1),f(i,j+1)]);return Q}
function rng(s){return()=>{s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
function cloud(p,n,seed,R){const r=rng(seed),out=[];while(out.length<n){const c=2*r()-1,t=TAU*r(),s=Math.sqrt(1-c*c),z=[R*s*Math.cos(t),R*c,R*s*Math.sin(t)];if(p.P(z)<=1)continue;const b=project(p,z).b;out.push({b,l:p.lab(b)})}return out}
return{M,F,project,mesh,cloud,H}})();
function geoDemo(id,set,title,z0,view,note){const h=document.getElementById(id);if(!h)return;const names=Object.keys(set);let cur=names[0],az=view[0],el=view[1],z=z0.slice(),cl=null;const pal={'{1, 2, 3}':'#0B5394','{1, 2}':'#E39A1B','{2, 3}':'#18987F','{1, 3}':'#C657CD','{1}':'#B3261E','{2}':'#111111','{3}':'#8A5A00','all different':'#0B5394','β₁ = β₂':'#E39A1B','β₂ = β₃':'#18987F','all three equal':'#C657CD'};
h.className='demo';h.innerHTML=`<p class="t">${title}</p><div class="b"></div><div class="g2"><canvas width="760" height="700" role="img" aria-label="Constraint region of the penalty with the least squares estimate and the penalized estimate"></canvas><div class="side"><div class="s"></div><p class="o" aria-live="polite"></p><button class="c">Project 2,000 random estimates</button><div class="tab" aria-live="polite"></div></div></div><p class="k"><span style="color:#E39A1B">●</span> least squares estimate &nbsp; <span style="color:#B3261E">●</span> penalized estimate &nbsp; <span style="color:#111">━</span> ${note}</p>`;
const C=h.querySelector('canvas'),x=C.getContext('2d'),B=h.querySelector('.b'),O=h.querySelector('.o'),T=h.querySelector('.tab'),SB=h.querySelector('.s'),K={};names.forEach(n=>K[n]=GEO.mesh(set[n]));const SC=set[names[0]].prism?150:205;
function rot(p){const a=p[0]*Math.cos(az)-p[2]*Math.sin(az),c=p[0]*Math.sin(az)+p[2]*Math.cos(az);return[a,p[1]*Math.cos(el)-c*Math.sin(el),p[1]*Math.sin(el)+c*Math.cos(el)]}
const sx=q=>[C.width/2+SC*q[0],C.height/2-SC*q[1]];
function line(a,b,col,w,dash){const p=sx(rot(a)),q=sx(rot(b));x.strokeStyle=col;x.lineWidth=w;x.setLineDash(dash||[]);x.beginPath();x.moveTo(...p);x.lineTo(...q);x.stroke();x.setLineDash([])}
function dot(p,r,col,ring){const q=sx(rot(p));x.beginPath();x.arc(q[0],q[1],r,0,7);x.fillStyle=col;x.fill();if(ring){x.strokeStyle='#fff';x.lineWidth=2;x.stroke()}}
function show(){const p=set[cur],res=GEO.project(p,z),b=res.b;x.clearRect(0,0,C.width,C.height);const L=1.95;
 [[1,0,0],[0,1,0],[0,0,1]].forEach((e,j)=>{line(e.map(v=>-L*.8*v),e.map(v=>L*.8*v),'#9a9a9a',1.5);});
 const P=K[cur].map(f=>{const r=f.map(rot),a=r[2].map((v,i)=>v-r[0][i]),c=r[3].map((v,i)=>v-r[1][i]);let n=[a[1]*c[2]-a[2]*c[1],a[2]*c[0]-a[0]*c[2],a[0]*c[1]-a[1]*c[0]];const m=Math.hypot(...n)||1;n=n.map(v=>v/m);const g=[0,1,2].map(i=>(r[0][i]+r[1][i]+r[2][i]+r[3][i])/4);if(n[0]*g[0]+n[1]*g[1]+n[2]*g[2]<0)n=n.map(v=>-v);return{r,z:g[2],n}}).sort((u,v)=>u.z-v.z);
 P.forEach(f=>{const s=Math.max(0,f.n[0]*-.35+f.n[1]*.6+f.n[2]*.72),t=.25+.75*s,c=[70,130,190].map((v,i)=>Math.round(v*(1-t)+[232,242,250][i]*t));x.beginPath();f.r.forEach((q,i)=>{const w=sx(q);i?x.lineTo(...w):x.moveTo(...w)});x.closePath();x.fillStyle=x.strokeStyle=`rgba(${c},${cl?.55:.8})`;x.lineWidth=.6;x.fill();x.stroke()});
 p.feat.forEach(f=>{for(let i=1;i<f.length;i++){const d=(rot(f[i])[2]+rot(f[i-1])[2])/2;line(f[i-1],f[i],d>=-.02?'#111':'rgba(17,17,17,.28)',d>=-.02?4:2.5)}});p.pts.forEach(q=>dot(q,rot(q)[2]>=-.02?8:5,rot(q)[2]>=-.02?'#111':'rgba(17,17,17,.35)'));
 if(cl)cl.d.forEach(q=>{if(rot(q.b)[2]>-.05)dot(q.b,4,cl.c[q.l])});
 else{const r=Math.hypot(...z.map((v,i)=>v-b[i])),q=sx(rot(z));x.beginPath();x.arc(q[0],q[1],r*SC,0,7);x.fillStyle='rgba(227,154,27,.13)';x.fill();x.strokeStyle='rgba(203,131,21,.8)';x.lineWidth=2;x.stroke();line(z,b,'#CB8315',2.5,[7,6]);dot(z,11,'#E39A1B',true);dot(b,11,'#B3261E',true)}
 [[1,0,0],[0,1,0],[0,0,1]].forEach((e,j)=>{const q=sx(rot(e.map(v=>L*.9*v)));x.fillStyle='#222';x.font='600 26px system-ui,sans-serif';x.textAlign='center';x.textBaseline='middle';x.fillText('β'+'₁₂₃'[j],q[0],q[1])});
 const f=v=>(Math.abs(v)<1e-5?0:v).toFixed(2).replace('-','−');O.innerHTML=`Penalized estimate:<br><b>(${b.map(f).join(', ')})</b><br>`+(p.prism?`Pattern: <b>${p.lab(b)}</b>`:`Nonzero coefficients: <b>${p.lab(b)}</b>`)}
['₁','₂','₃'].forEach((s,j)=>{const l=document.createElement('label'),i=document.createElement('input'),t=document.createElement('span');i.type='range';i.min=-1.6;i.max=1.6;i.step=.02;i.value=z[j];i.setAttribute('aria-label','Least squares estimate of coefficient '+(j+1));t.textContent='β'+s;l.appendChild(t);l.appendChild(i);i.oninput=()=>{z[j]=+i.value;cl=null;T.innerHTML='';show()};SB.appendChild(l)});
function tally(){const d=GEO.cloud(set[cur],2000,20261223,1.7),n={};d.forEach(q=>n[q.l]=(n[q.l]||0)+1);const k=Object.keys(n).sort((a,b)=>n[b]-n[a]),c={};k.forEach(l=>c[l]=pal[l]||'#666');cl={d,c};T.innerHTML=k.map(l=>`<div class="row"><span class="q">${l}</span><span class="bar"><i style="width:${n[l]/20}%;background:${c[l]}"></i></span><span>${(n[l]/20).toFixed(0)}%</span></div>`).join('');show();return n}
h.querySelector('.c').onclick=tally;names.forEach(n=>{const b=document.createElement('button');b.textContent=n;b.onclick=()=>{cur=n;const on=!!cl;cl=null;T.innerHTML='';[...B.children].forEach(q=>q.setAttribute('aria-pressed',q===b));on?tally():show()};b.setAttribute('aria-pressed',n==cur);if(names.length>1)B.appendChild(b)});
let dr=null;C.style.touchAction='pan-y';C.style.cursor='grab';C.onpointerdown=e=>{dr=[e.clientX,e.clientY,az,el];C.setPointerCapture&&C.setPointerCapture(e.pointerId)};C.onpointermove=e=>{if(!dr)return;az=dr[2]-(e.clientX-dr[0])*.01;el=Math.max(-1.4,Math.min(1.4,dr[3]+(e.clientY-dr[1])*.01));show()};C.onpointerup=C.onpointercancel=()=>{dr=null};show()}
