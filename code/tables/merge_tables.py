"""Merge all three E5 panels and render each metric separately."""
import csv
from pathlib import Path
from main_tables import OUT,GRAPHS,ABBR,ORDER,aggregate,write_csv

def main():
    aggregate()
    rows=[]
    for file in ['main_summary.csv','scope_summary.csv']:
        rows.extend(csv.DictReader((OUT/file).open(encoding='utf8')))
    write_csv(OUT/'summary.csv',rows)
    tex=[]
    for tab in ('1','2'):
        for metric,label in [('identity_accuracy','Identity accuracy'),('query_f1','Coarse-query F1')]:
            group=[r for r in rows if r['table']==tab and r['metric']==metric]
            assert len(group)==(16 if tab=='1' else 32)
            complete=all(r['balanced_complete']=='True' for r in group)
            tex += [r'\begin{table*}[t]',r'\centering\small',r'\caption{Table '+tab+ ' protocol. '+label+r' (\%), mean and conditional 95\% interval. '+('Balanced seeds.' if complete else 'Available completed seeds are listed in the accompanying CSV.')+'}',
                    r'\begin{tabular}{lrrrr}',r'\hline']
            cell=lambda r:f"{float(r['available_mean']):.1f} [{float(r['available_lo']):.1f}, {float(r['available_hi']):.1f}]"
            if tab=='1':
                tex += [r'Corpus & Closed row & Closed assignment & Expanded row & Expanded assignment \\',r'\hline']
                for g in GRAPHS:
                    lookup={(r['regime'],r['decoder']):cell(r) for r in group if r['graph']==g}
                    tex.append(' & '.join([ABBR[g]]+[lookup[reg,dec] for reg in ['closed','expanded'] for dec in ['row','dense']])+r' \\')
            else:
                tex += ['Scorer & '+' & '.join(ABBR[g] for g in GRAPHS)+r' \\',r'\hline']
                for name in ORDER:
                    lookup={r['graph']:cell(r) for r in group if r['learner']==name}
                    tex.append(' & '.join([name]+[lookup[g] for g in GRAPHS])+r' \\')
            tex += [r'\hline\end{tabular}',r'\end{table*}','']
    (OUT/'table.tex').write_text('\n'.join(tex)+'\n'+(OUT/'scope_table.tex').read_text(encoding='utf8'),encoding='utf8')
if __name__=='__main__':main()
