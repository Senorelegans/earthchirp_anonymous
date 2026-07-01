import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
# 104-species ECOSoundSet few-shot, RECORDING-DISJOINT split, mean +/- s.d. over 5 seeds (95_fewshot_recdisjoint.py)
K=[0,1,2,3,5,10]
sp=[44.0,34.0,42.5,46.2,51.9,58.0]; spe=[1.7,2.3,2.8,2.0,0.7,1.1]
ge=[53.9,43.1,51.4,54.3,59.7,64.5]; gee=[2.1,2.1,2.6,1.4,1.2,1.6]
out="./figs"
fig,ax=plt.subplots(figsize=(6,4.3))
# distinct purple pair (nested levels) so 4a doesn't share an encoding with the adjacent 4b
ax.errorbar(K,sp,yerr=spe,fmt="-o",c="#6a4c93",lw=2,capsize=3,label="species top-1")
ax.errorbar(K,ge,yerr=gee,fmt="-s",c="#b08fc7",lw=2,capsize=3,label="genus top-1")
ax.set_xlabel("K = local reference clips per species",fontsize=10)
ax.set_ylabel("accuracy on held-out recordings (%)",fontsize=10)
ax.set_title("Few-shot local adaptation recovers cross-dataset ID\n(ECOSoundSet, 104 species, mean +/- s.d. over 5 seeds)",fontsize=10)
ax.set_ylim(0,85); ax.legend(fontsize=9); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(f"{out}/fig_fewshot_adaptation.png",dpi=600); print("wrote fig_fewshot_adaptation.png (5-seed error bars)")
