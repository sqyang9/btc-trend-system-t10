from pathlib import Path
import json,csv,math,sys
p=Path(sys.argv[1])
cases=['main','since2023','since2025','since2026','zero','negative','cost','coarse','fixed5','fixed10']
read=lambda s:json.loads((p/(s+'.json')).read_text())
runs={c:read(c) for c in cases}
names={'R':'T10R1 基准','A':'禁止新开 S','B':'联动清 S','C':'动态杠杆','AB':'禁止新开＋联动','AC':'禁止新开＋动态','BC':'联动＋动态','ABC':'全部三项'}
with (p/'summary.csv').open('w',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['情景','编号','方案','期末权益 USDT','期末倍数','总收益 %','复合年化 %','最大回撤 %','回撤峰值 UTC','回撤谷底 UTC','停机 UTC','手续费 USDT','滑点 USDT','资金费 USDT'])
    for case,rr in runs.items():
        for d in rr:w.writerow([case,d['tag'],names[d['tag']]]+[d[k] for k in ['final','multiple','total_pct','cagr','mdd','peak','trough','kill','fees','slippage','funding']])
daily=list(csv.reader((p/'daily.csv').open()))[1:]
data=json.dumps([runs,names,read('attribution'),[[r[0][:10]]+list(map(float,r[1:])) for r in daily]],ensure_ascii=False,separators=(',',':'))
html="""<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>T10R1｜全 USDT 永续对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#153044;font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1160px,95%);margin:35px auto}header{padding:26px 30px;background:#113448;color:#fff;border-radius:16px}
h1{font-size:clamp(23px,3vw,36px);margin:.3em 0;line-height:1.3}header small{color:#92e9d6}
h2{font-size:20px;margin:0 0 12px}section{background:white;margin:18px 0;border-radius:15px;padding:22px;box-shadow:0 2px 5px #10243508}
small,.note{font-size:14px;color:#506374}b{color:#00695b}strong{color:#af451a}
select{border:1px solid #b2c4cc;background:white;font:inherit;padding:5px 9px;border-radius:6px;max-width:100%}
table{border-collapse:collapse;width:100%;white-space:nowrap}th,td{padding:9px 12px;text-align:right;border-bottom:1px solid #e4e9ed}th{color:#4d6372;background:#f3f6f7;font-size:14px}th:first-child,td:first-child{text-align:left}
tr.base{background:#e1f4f1}tr.chosen{background:#fff1e8}label{display:inline-block;margin:0 15px 9px 0}
.scroll{overflow:auto}svg{min-width:650px;width:100%;display:block}input{width:98%;accent-color:#af451a}
#caption{font-size:15px}p{margin:9px 0}.pair{display:grid;gap:16px;grid-template-columns:1fr 1fr}.pair div{border-left:3px solid #197c74;padding-left:13px}
@media(max-width:700px){.pair{grid-template-columns:1fr}section,header{padding:15px}body{font-size:15px}}
</style><main>
<header><small>BTC-USDT-SWAP　 /　离线模拟　 /　T10R1</small><h1>三条交易规则，八组收益与回撤</h1>
2019-12-16 至 2026-11-22 UTC　·　初始 1,000 USDT　·　4 小时信号，5 分钟行情</header>
<section><div class="pair"><div><b>全样本</b><br>禁止新开 S 错过了多次上涨。全部组合的年化比基准低 26.04 个百分点，最大回撤加深 9.93 个百分点。</div><div><b>近期独立起跑</b><br>2026 年起跑时全部组合亏损 10.23%，好于基准的 17.39% 亏损。近期优势没有贯穿全样本。</div></div></section>
<section><h2>01　同一起点的比较</h2>
<p>A 在 Core 目标为零时禁止新开 S，保留已有仓位。B 仅在 Core 由正变零时同步清 S。C 依据近期波动和实时敞口调整杠杆上限。</p>
<label>情景 <select id="scenario"><option value="main">全样本 · 每 8h +0.01%</option><option value="since2023">2023 年初独立起跑</option><option value="since2025">2025 年初独立起跑</option><option value="since2026">2026 年初独立起跑</option><option value="zero">零资金费</option><option value="negative">每 8h −0.005%</option><option value="cost">滑点加倍至 0.10%</option><option value="coarse">风险检查仅 5 分钟开收盘</option><option value="fixed5">C 固定压力跌幅 5%</option><option value="fixed10">C 固定压力跌幅 10%</option></select></label>
<div class="scroll"><table><thead><tr><th>方案</th><th>期末 USDT</th><th>权益倍数</th><th>总收益</th><th>年化</th><th>最大回撤</th><th>回撤改善¹</th></tr></thead><tbody id="metrics"></tbody></table></div>
<p class="note">¹ 相对同情景基准的百分点，正值表示回撤变浅。各时间段以 1,000 USDT 空仓起跑，沿用历史预热信号，未继承此前 S 仓位。压力测试只重跑 C 和 ABC，基准不受该参数影响。</p></section>
<section><h2>02　主情景逐日路径</h2>
<label>对比基准 <select id="pick"></select></label><label>指标 <select id="kind"><option>权益（对数）</option><option>日末回撤</option></select></label>
<div class="scroll"><svg id="plot" viewBox="0 0 1040 300"></svg></div>
<input id="day" aria-label="观察日期" type="range" min="0"><div id="caption"></div><p class="note">此图固定为全样本主情景。日末曲线含最后一个不足全天的观察点，最大回撤表按 5 分钟收盘统计。</p></section>
<section><h2>03　逐次改变单一事件</h2><p>每一行均从基准重新模拟，仅改变当天这一次入场或退出，其后继续按原规则执行。右列为相对基准期末权益的变化，不能直接相加。</p>
<div class="scroll"><table><thead><tr><th>时间 UTC</th><th>单次变化</th><th>腿</th><th>期末差异</th></tr></thead><tbody id="attribution"></tbody></table></div></section>
<section><h2>04　模拟边界</h2><p>假设每边手续费 0.06%、滑点 0.05%，多头每 8 小时付 0.01%。历史真实资金费、逐秒成交和深度未知。按 350 USDT 分片，假设全部能在入场窗口成交，资金规模增大时会高估可执行性。未模拟强平、断线或拒单。</p>
<p>用前 42 根完整 4h 对数收益的样本标准差乘 2√6，限制压力跌幅 d 在 5% 到 10%。C 上限取 2.95 和 3.10 ÷ (1 + 2.10d) 的较小值，约 2.56 至 2.81 倍。主情景对从开盘到最低价的下行路径按每步不超过开盘价 0.25% 近似检查，真实跳空不插值。超过 3.10 倍锁定停机。</p>
<p>历史复盘不代表实盘收益。B 在基准路径上只触发两次，证据有限。所有改动仅在本地模拟。</p></section></main>
<script>
const [cases,names,events,daily]=PAYLOAD, el=x=>document.getElementById(x), tags=Object.keys(names),fmt=x=>x.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}),pct=x=>fmt(x)+'%',signed=x=>(x>0?'+':'')+fmt(x);
el('pick').innerHTML=tags.slice(1).map(t=>'<option value="'+t+'">'+t+' '+names[t]+'</option>').join('');el('pick').value='ABC';
function metrics(){let rows=cases[el('scenario').value];if(rows.length===2)rows=[cases.main[0],...rows];
el('metrics').innerHTML=rows.map(v=>'<tr class="'+(v.tag==='R'?'base':v.tag===el('pick').value?'chosen':'')+'"><td>'+v.tag+'　'+names[v.tag]+'</td><td>'+fmt(v.final)+'</td><td>'+fmt(v.multiple)+'×</td><td>'+pct(v.total_pct)+'</td><td>'+pct(v.cagr)+'</td><td>'+pct(v.mdd)+'</td><td>'+signed(v.mdd-rows[0].mdd)+'</td></tr>').join('')}
const day=el('day');day.max=daily.length-1;day.value=day.max;
function plot(){metrics();let k=el('pick').value,dd=el('kind').selectedIndex,x=i=>75+i*935/(daily.length-1),y=v=>dd?25-3*v:264-(Math.log10(v)-2.6)*86;
let series=[1,tags.indexOf(k)+1].map(j=>{let peak=1000;return daily.map(a=>{peak=Math.max(peak,a[j]);return dd?(a[j]/peak-1)*100:a[j]})});
let html='';for(let v of (dd?[0,-20,-40,-60,-80]:[500,1000,5000,10000,50000,100000,200000]))html+='<path d="M75 '+y(v)+'h935" stroke="#e4e9ed"/><text x="66" y="'+(y(v)+5)+'" text-anchor="end" font-size="13">'+v+(dd?'%':'')+'</text>';
daily.forEach((r,i)=>{if(r[0].endsWith('01-01'))html+='<text x="'+x(i)+'" y="290" font-size="14">'+r[0].slice(0,4)+'</text>'});
series.forEach((s,j)=>html+='<polyline fill="none" stroke-width="1.7" stroke="'+['#00695b','#b64c1b'][j]+'" points="'+s.map((v,i)=>x(i).toFixed(1)+','+y(v).toFixed(1)).join(' ')+'"/>');
el('plot').innerHTML=html+'<path id="line" stroke="#41576b" stroke-dasharray="3 4"/>';
day.oninput=()=>{let i=+day.value;el('line').setAttribute('d','M'+x(i)+' 12v255');el('caption').innerHTML=daily[i][0]+'　<b>T10R1 '+(dd?pct:fmt)(series[0][i])+'</b>　<strong>'+k+' '+(dd?pct:fmt)(series[1][i])+'</strong>'};day.oninput()}
el('scenario').onchange=metrics;el('kind').onchange=el('pick').onchange=plot;plot();
el('attribution').innerHTML=events.map(e=>'<tr><td>'+e.UTC.slice(0,16).replace('T',' ')+'</td><td>'+(e.tag==='A'?'拦截入场':'联动退出')+'</td><td>'+e.leg+'</td><td>'+signed(e.relative_terminal_pct)+'%</td></tr>').join('')
</script></html>"""
(p/'comparison.html').write_text(html.replace('PAYLOAD',data))
