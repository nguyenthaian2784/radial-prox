"""Draw the dual contacts of the two analytically specified examples in the manuscript."""
from output_paths import OUTPUT_ROOT

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

ROOT = OUTPUT_ROOT


def main():
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.1), layout='constrained')
    for ax, label in zip(axes, (r'$v_2$',r'$v_3$')):
        ax.add_patch(Rectangle((-1,-1),2,2,facecolor='#eaf2f1',edgecolor='#274854',lw=1.3))
        ax.set(aspect='equal',xlim=(.39,1.13),ylim=(.39,1.13),xlabel=r'$v_1$',ylabel=label)
        ax.set_xticks([.4,.6,.8,1])
        ax.set_yticks([.4,.6,.8,1])
        ax.spines[['right','top']].set_visible(False)
    left, right = axes
    left.set_title('One active cube facet',fontsize=11)
    left.add_patch(Circle((.8,.8),.2,facecolor='#b5d3d1',edgecolor='#005e68',lw=1.8))
    left.plot([.8,1],[.8,.8],'--',c='#005e68',lw=1)
    left.plot([.8,.8],[.8,1],'--',c='#005e68',lw=1)
    left.scatter([1,.8],[.8,1],c=['#a34324','#005e68'],zorder=4,s=27)
    left.text(.81,.743,r'$\rho^*=1/5$',fontsize=10)
    left.annotate(r'$\xi$',(1,.8),xytext=(6,2),textcoords='offset points',fontsize=13)
    left.text(.48,.46,'The second contact determines\nthe largest admissible radius.',fontsize=8.5)
    right.set_title('Two active cube facets',fontsize=11)
    t=.26
    center=np.ones(2)*(1-t/np.sqrt(2))
    right.add_patch(Circle(center,t,facecolor='none',edgecolor='#aa4c2c',linestyle='--',lw=1.7))
    right.plot([center[0],1],[center[1],1],':',c='#aa4c2c',lw=1)
    right.scatter(1,1,c='#a34324',zorder=4,s=27)
    right.annotate(r'$\xi_{1,3}$',(1,1),xytext=(3,6),textcoords='offset points',fontsize=11)
    right.text(.48,.46,'Every positive-radius disk\ncrosses both supporting lines.',fontsize=8.5)
    (ROOT/'figures').mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT/'figures'/'contacts.pdf', metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__ == '__main__':
    main()
