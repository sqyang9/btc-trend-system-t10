"""Generate a self-contained comparison of offline scenarios."""
import csv,json,sys
from pathlib import Path
root=Path(sys.argv[1])
def get(folder):
    with (folder/'daily.csv').open() as f:
        rows=list(csv.reader(f))[1:]
    return [r[0][:10] for r in rows],[[float(x) for x in r[1:]] for r in rows],json.loads((folder/'replay.json').read_bytes())
dates,a,results=get(root)
dates2,b,results2=get(root/'strict')
assert dates==dates2 and len(a)==len(b)
data=json.dumps([dates,a,b,results,results2],separators=(',',':'))
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>T11 离线对照</title>
<style>
body{margin:4% auto;padding:0 20px;max-width:1040px;background:#f6f6f1;color:#192938;font:16px/1.65 system-ui}
h1{line-height:1.2}small{font-size:13px;color:#51636e}select{font:inherit;border:1px solid #bbb;padding:6px;background:white;border-radius:5px}
label{margin-right:16px;display:inline-block;margin-bottom:12px}section{background:white;padding:1em;border-radius:12px;margin:1em 0;overflow:auto}svg{width:100%;min-width:540px}
table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;padding:.6em;border-bottom:1px solid #ddd}td:first-child,th:first-child{text-align:left}
b{color:#006c61}strong{color:#984019}input{width:98%}h2{font-size:18px;margin:0}p{margin:.55em 0}
</style>
<small>T11　/　离线研究　/　2019-12-16 至 2026-11-22 UTC</small>
<h1>现货 Core 与两种合约结算方式</h1>
<p>Core 为空时拦截了 6 次 S1 和 3 次 S2 入场。54 次清仓中，1 次需要先退出仍持有的合约。</p>
<p><strong>模拟情景，未接入实盘。</strong> 现货和两种永续共用一条价格序列，未模拟真实强平、借币成本、盘口或基差。跨币种情景假定具备资格。</p>
<section>
<label>压力跌幅 <select id="stress"><option>5%</option><option>10%</option></select></label>
<label>每 8 小时假设资金费率 <select id="fee"><option>0%</option><option selected>+0.01%</option></select></label>
<label>图表 <select id="metric"><option>日末权益（对数轴）</option><option>日末回撤</option></select></label>
<p><b>━ BTC 币本位</b>　　 <strong>━ BTC 抵押、USDT 结算</strong></p>
<svg id="chart" viewBox="0 0 960 310"></svg>
<input type="range" aria-label="每日观察位置" id="day" min="0"><p id="point"></p>
<table><thead><tr><th>模拟方案</th><th>预留 USDT</th><th>期末权益</th><th>5 分钟最大回撤</th><th>动态减仓成交笔数</th></tr></thead><tbody id="result"></tbody></table>
<small>资金单位为 USDT。初始 1,000。图形使用 UTC 日末快照，表格包含最后不足一天的数据，因此图形末点、最大回撤与表格可能不同。拖动滑块可查看逐日数值。</small></section>
<h2>如何读这些结果</h2><p>动态上限随权益、抵押折扣和结算余额变化。压力跌幅用于设计杠杆缓冲，不是最大损失承诺。两种方案的预留现金不同，结果不能单独归因于合约类型。</p>
<p>假定 BTC 折扣 10%，现货单边手续费 0.10%，合约 0.06%，另加单边滑点 0.05%。极端行情可能在模拟减仓前已发生强平。原 T10R1 未更改。</p>
<script>
const [dates,a,b,r,s]=DATA,el=id=>document.getElementById(id),day=el('day');
day.max=dates.length-1;day.value=day.max;
function render(){
const i=el('fee').selectedIndex,k=el('stress').selectedIndex,dd=el('metric').selectedIndex,rows=k?b:a,
sets=[i,i+2].map(j=>{let peak=1000;return rows.map(row=>{peak=Math.max(peak,row[j]);return dd?100*(row[j]/peak-1):row[j]})});
let scale=v=>dd?v:Math.log10(v),lo=dd?-80:2,hi=dd?0:6,x=n=>66+870*n/(dates.length-1),y=v=>265-240*(scale(v)-lo)/(hi-lo),g='';
for(let z=0;z<5;z++){
let v=dd?-20*z:10**(6-z);g+='<path d="M66 '+y(v)+'h870" stroke="#e2e6e9"/><text x="59" y="'+(y(v)+5)+'" text-anchor="end" font-size="13">'+(dd?v+'%':v.toLocaleString())+'</text>'}
dates.forEach((d,n)=>{if(d.endsWith('01-01'))g+='<text x="'+x(n)+'" y="293" font-size="13">'+d.slice(0,4)+'</text>'});
sets.forEach((vs,j)=>g+='<polyline fill="none" stroke="'+['#006c61','#984019'][j]+'" stroke-width="1.6" points="'+vs.map((v,n)=>x(n).toFixed(1)+','+y(v).toFixed(1)).join(' ')+'"/>');
el('chart').innerHTML=g+'<path id="cursor" stroke="#334455" stroke-dasharray="4 4"/>';
el('result').innerHTML=[i,i+2].map((n,j)=>{let v=(k?s:r)[n];return '<tr><td>'+['币本位','跨币种'][j]+'</td><td>'+Math.round(v.reserve_ratio*100)+'%</td><td>'+v.end.toLocaleString()+'</td><td>'+v.max_drawdown_pct+'%</td><td>'+v.counts.dynamic_trim+'</td></tr>'}).join('');
day.oninput=()=>{let n=Number(day.value);el('cursor').setAttribute('d','M'+x(n)+' 25v240');el('point').textContent=dates[n]+' UTC　币本位 '+sets[0][n].toFixed(2)+(dd?'%':'')+'　跨币种 '+sets[1][n].toFixed(2)+(dd?'%':'')};
day.oninput()}
document.querySelectorAll('select').forEach(t=>t.onchange=render);render()
</script></html>"""
(root/'T11.html').write_text(html.replace('DATA',data))
