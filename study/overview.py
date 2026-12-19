"""Generate the repository's paired-outcomes chart from the published issue rows."""
from build import plt, label, read, OUT, TEAL, INK, GRAY, RUST

rows = read("repair.csv")
keys = sorted({r["instance_id"] for r in rows})
fig = plt.figure(figsize=(12, 5))
label(fig,.035,.94,"Beyond Retrieval",26,INK,True)
label(fig,.965,.918,"GEMMA 4   /   31B",13,TEAL,True,"right")
label(fig,.035,.814,"One column per issue. Retrying can fix the edit and still fail the tests.",15,GRAY)
ax = fig.add_axes([.179,.196,.704,.495])
colors = {"pass":TEAL, "pytest_fail":RUST, "apply_fail":"#A5B1C2", "parse_fail":"#A5B1C2"}
for y,limit,arm in [(3.35,"8192","baseline"),(2.35,"8192","harness_v2_repair"),
                    (1,"16384","baseline"),(0,"16384","harness_v2_repair")]:
    group = {r["instance_id"]:r["outcome"] for r in rows if r["limit"]==limit and r["arm"]==arm}
    for x,key in enumerate(keys):
        ax.bar(x,.8,bottom=y-.4,width=.88,color=colors[group[key]])
        if group[key]!="pass":
            ax.text(x,y,"×" if group[key]=="pytest_fail" else "–",ha="center",va="center",
                    color="white" if group[key]=="pytest_fail" else INK,weight="bold",size=14)
    ax.text(32,y,str(list(group.values()).count("pass"))+" / 32",va="center",size=14,weight="bold")
ax.set(xlim=(-.5,31.5),ylim=(-.6,4),xticks=[])
ax.set_yticks([3.35,2.35,1,0],["8K   Single","8K   Repair","16K   Single","16K   Repair"])
ax.tick_params(length=0,pad=9,labelsize=13)
ax.spines[:].set_visible(False)
label(fig,.035,.125,"■  Passed",13,TEAL,True)
label(fig,.205,.125,"×  Failed tests",13,RUST,True)
label(fig,.41,.125,"–  Parse or apply failure",13,GRAY,True)
label(fig,.965,.121,"8K / 16K per response",12,GRAY,False,"right")
fig.savefig(OUT/"overview.png",dpi=160)
