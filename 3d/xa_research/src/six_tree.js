let graphs={},reasons={},found=[],findex=0
function showTrees(d){
 graphs=d.graphs;reasons=d.reasons
 for(const name of d.pairs)$('pairs').add(new Option(name.replace('_',' · '),name))
 for(let [key,set] of Object.entries(graphs))set.connected.forEach((v,i)=>{if(v.robust)found.push([key,i])})
 $('finding').disabled=!found.length
 change()
}
function setTree(){
 localTree=graphs[$('pairs').value.split('_')[0]][$('tree').value]
 const xyz=localTree.flatMap(p=>p.xyz.flat())
 shape=viewState(xyz)
 let menu=$('path');menu.replaceChildren()
 localTree.forEach((p,j)=>menu.add(new Option((j+1)+' · '+p.cls+(p.robust?' · повтор':'') ,j)))
 pick=0;axisYaw=-.32;axisTilt=.18;gzoom=1;drawTree();facts()
}
function facts(){
 const x=localTree[pick]
 if(!x)return
 const fmt=v=>v==null?'—':Number(v).toFixed(2).replace('.',',')
 const label= x.status==='rejected'?'Отклонено':x.status==='accepted'?'Принято при проверке':'Недостаточно данных'
 const details=$('facts');details.replaceChildren()
 function line(tag,txt){let e=document.createElement(tag);e.textContent=txt;details.appendChild(e)}
 line('strong',x.cls)
 line('p',label+' · '+x.name)
 line('p','Длина '+fmt(x.length)+' u · диаметр '+fmt(x.diam)+' u · угол '+fmt(x.angle)+(x.angle===null?'':'°'))
 line('p','Поддержка на исходном кадре в '+x.views+' проекциях. '+(x.robust?'При переносе на соседние кадры стык выдержал проверку и сдвинутые контроли. Независимого подтверждения нет.':x.repeat?'Стык повторился на соседних кадрах. Расширенный контроль не пройден.':''))
 line('p',x.reasons.map(k=>reasons[k]||k).join(' · ')||'Для уверенного названия нужны анатомические ориентиры.')
 $('gtag').textContent=localTree.length+' путей · '+(pick+1)+' выбран'
}
function drawTree(){
 if(!localTree||!shape)return
 let c=$('graph'),a=c.getContext('2d'),[w,h,r]=dims(c),L=Math.min(w,h)*.47*gzoom/shape.radius
 let P=projection(axisYaw,axisTilt,shape,L,w,h)
 a.clearRect(0,0,w,h);a.lineCap='round';a.lineJoin='round';treeIndex=[]
 let order=localTree.map((p,j)=>j).filter(j=>j!==pick);order.push(pick)
 for(const j of order){
  const p=localTree[j],q=p.xyz.map(x=>P(...x));if(!q.length)continue
  a.strokeStyle=j===pick?'#ffcf74':p.status==='rejected'?'#9c7381':'#72cec2';a.globalAlpha=j===pick?1:.64
  a.lineWidth=Math.min(9,Math.max(1.35,(p.diam||1)*L))+(j===pick?2:0);a.beginPath()
  q.forEach(([x,y,z],i)=>{if(i)a.lineTo(x,y);else a.moveTo(x,y);treeIndex.push([x,y,j])})
  a.stroke()
  if(p.robust){a.globalAlpha=1;a.strokeStyle='#43e4ff';a.lineWidth=2*r;a.beginPath();a.arc(q[0][0],q[0][1],7*r,0,Math.PI*2);a.stroke()}
 }
 a.globalAlpha=1
}
function pickPath(e){const c=$('graph'),b=c.getBoundingClientRect(),r=c.width/b.width;let d=14*r
 for(let [x,y,j] of treeIndex){let dist=Math.hypot((e.clientX-b.left)*r-x,(e.clientY-b.top)*r-y);if(dist<d){pick=j;d=dist}}
 $('path').selectedIndex=pick;facts();drawTree()
}
$('path').onchange=()=>{pick=$('path').selectedIndex;facts();drawTree()}
$('tree').onchange=setTree
$('finding').onclick=()=>{
 if(!found.length)return
 const [k,i]=found[findex++%found.length]
 $('pairs').value=Array.from($('pairs').options).find(o=>o.value.startsWith(k+'_')).value
 $('tree').value='connected';change();pick=i;$('path').selectedIndex=i;facts();drawTree()
}
function showBolus(d){
 curves=d;const s=$('curve');s.replaceChildren()
 d.forEach((v,j)=>s.add(new Option(v.label,j)))
 s.onchange=drawChart;drawChart()
}
function drawChart(){
 if(!curves.length)return
 const a=curves[$('curve').selectedIndex],c=$('chart'),ctx=c.getContext('2d')
 const [W,H,r]=dims(c),w=W/r,h=H/r,x0=52,x1=w-14,y0=20,y1=h-40
 const lines=['observed','motion','transport','reverse']
 let vals=lines.flatMap(k=>a[k]),mn=Math.min(...vals),mx=Math.max(...vals);const margin=Math.max(.001,(mx-mn)*.12);mn-=margin;mx+=margin
 let X=x=>x0+(x1-x0)*(x-a.x[0])/(a.x.at(-1)-a.x[0]||1),Y=y=>y1-(y1-y0)*(y-mn)/(mx-mn)
 ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,w,h);ctx.fillStyle='#edf2f2'
 for(let i of a.hidden){let x=X(a.x[i]),p=X(a.x[Math.max(i-1,0)]),q=X(a.x[Math.min(i+1,a.x.length-1)]);ctx.fillRect((x+p)/2,y0,(q-p)/2,y1-y0)}
 ctx.font='12px Segoe UI';ctx.strokeStyle='#d6e0e3';ctx.fillStyle='#526b75';ctx.lineWidth=1
 for(let j=0;j<=4;j++){let v=mn+(mx-mn)*j/4;ctx.beginPath();ctx.moveTo(x0,Y(v));ctx.lineTo(x1,Y(v));ctx.stroke();ctx.fillText(v.toFixed(3).replace('.',','),1,Y(v)+4)}
 for(let j=0;j<=3;j++){let x=a.x[0]+(a.x.at(-1)-a.x[0])*j/3;ctx.fillText(x.toFixed(2).replace('.',','),X(x)-12,y1+17)}
 ctx.fillText('Время, с',x0,y1+36);ctx.fillText('Относительное затемнение',x0,12)
 const skip=new Set(a.breaks||[])
 for(let [k,col] of [['reverse','#ba5680'],['transport','#d67817'],['motion','#007970'],['observed','#0d3244']]){
  ctx.beginPath();ctx.lineWidth=k==='observed'?1.5:2.6;ctx.strokeStyle=col
  for(let i=0;i<a.x.length;i++)ctx[i&&!skip.has(i)?'lineTo':'moveTo'](X(a.x[i]),Y(a[k][i]))
  ctx.stroke()
  if(k==='observed'){ctx.fillStyle=col;for(let i=0;i<a.x.length;i++){ctx.beginPath();ctx.arc(X(a.x[i]),Y(a[k][i]),2.6,0,2*Math.PI);ctx.fill()}}
 }
 $('curveNote').textContent='Средняя абсолютная ошибка на скрытых точках. Движение '+a.mae.motion.toFixed(5).replace('.',',')+', перенос '+a.mae.transport.toFixed(5).replace('.',',')+'. '+a.note
}
window.onresize=()=>{draw();drawTree();drawChart()};requestAnimationFrame(tick)
