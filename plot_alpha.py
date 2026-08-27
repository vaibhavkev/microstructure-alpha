import sys, warnings; sys.path.insert(0,'src'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.read_csv('results/dev_ic_grid.csv'); T=pd.read_csv('results/test_result.csv').iloc[0]
fig,ax=plt.subplots(1,3,figsize=(16,4.6))
fam={'ofi':[c for c in R.feature.unique() if c.startswith('ofi')],
     'momentum':[c for c in R.feature.unique() if c.startswith('mom')],
     'volatility':[c for c in R.feature.unique() if c.startswith('rv')],
     'impact/other':[c for c in R.feature.unique() if c.startswith(('kyle','spread','trade','log'))]}
for (lab,cols),c in zip(fam.items(),['#4a9eff','#a371f7','#d29922','#8b949e']):
    for i,f in enumerate(cols):
        d=R[R.feature==f].sort_values('h')
        ax[0].plot(d.h,d.ic,'-o',ms=3,color=c,alpha=.8,lw=1.4,label=lab if i==0 else None)
ax[0].axhline(0,color='#555',lw=1); ax[0].set_xscale('log')
ax[0].set(xlabel='forward horizon (seconds)',ylabel='Spearman IC (dev day)',
          title='IC decays with horizon\n120 feature x horizon configs, dev day only')
ax[0].legend(fontsize=8); ax[0].grid(alpha=.25)

b=R.loc[R.ic.abs().idxmax()]; d=R[R.feature==b.feature].sort_values('h')
ax[1].plot(d.h,d.ic,'-o',color='#4a9eff',lw=2,label='dev (Aug 13)')
ax[1].plot([T.horizon],[T.test_ic],'*',ms=17,color='#3fb950',label='TEST (Aug 14)')
ax[1].errorbar([T.horizon],[T.test_ic],yerr=[[T.test_ic-T.ci_lo],[T.ci_hi-T.test_ic]],
               color='#3fb950',capsize=4,lw=1.6)
ax[1].axhline(0,color='#555',lw=1); ax[1].set_xscale('log')
ax[1].set(xlabel='forward horizon (seconds)',ylabel='IC',
          title=f'{b.feature}: dev vs held-out test\ntest touched once, 95% block-bootstrap CI')
ax[1].legend(fontsize=8); ax[1].grid(alpha=.25)

g,cost=T.gross_bps,9.0
ax[2].bar(['gross edge\nper trade','round-trip\ntaker cost'],[g,cost],
          color=['#3fb950','#f85149'])
ax[2].set(ylabel='basis points',title=f'Statistically real, economically not tradeable\nedge is ~1/{cost/g:.0f} of cost')
ax[2].set_yscale('log'); ax[2].grid(alpha=.25,axis='y')
for i,v in enumerate([g,cost]): ax[2].text(i,v*1.15,f'{v:.3f} bps',ha='center',fontsize=9)
plt.tight_layout(); plt.savefig('results/alpha_summary.png',dpi=155)
print('wrote results/alpha_summary.png')
