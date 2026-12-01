# Recovery Remarks canonical taxonomy -- audit trail

201 distinct real raw values from `PITS DATA!Recovery REMARKS` collapse to 33 canonical dropdown entries, via core/remarks_classifier.py.

Regenerated after `docs/DATA_ISSUES.md`'s item 13: a full-dataset audit found 5 of these 201 values falling through to the default "Recovered" significance purely from a typo obscuring the real significance word (missing first letter or a transposition), now fixed in `remarks_classifier._TYPO_FIXES`; 3 others are genuinely outside the taxonomy (describe material, not significance) and are left at the default deliberately, not guessed at.

| Original text (real data) | Canonical ID | Canonical dropdown entry |
|---|---|---|
| Auriferrous  molten material | Recovered|none | Recovered |
| gold in laterite | Recovered|none | Recovered |
| nugget gold grains | Recovered|none | Recovered |
| Traces | Traces (insignificant mass)|none | Traces (insignificant mass) |
| Relics of gold particles;visible | Relics|none | Relics |
| Traces,<0.001 (bdl) | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| Visible traces of Au | Traces (insignificant mass)|none | Traces (insignificant mass) |
| Coarse gold particles;visible | Visible / specks|1 | Visible / specks of coarse grained Au particles observed |
| <0.001 (bdl) Relics of gold particles;visible  | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| medium grained gold particles | Recovered|2 | Medium grained Au particles observed |
| <0.001 (bdl) | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| fine grain gold particles;microscopic | Recovered|3 | Fine grained Au particles observed |
| Traces of Au | Traces (insignificant mass)|none | Traces (insignificant mass) |
| <0.001 (bdl). No speck of Au observed | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| <0.001 (bdl) No speck of Au observed | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| Fine to medium gAu grains; visible | Visible / specks|2-3 | Visible / specks of intermix of medium and fine grained Au particles observed |
| Relics of Au | Relics|none | Relics |
| Dominant very fine to medium grained Au particles | Recovered|2-4 | Intermix of medium and very fine grained Au particles observed |
| <0.001 (bdl). Relics of Au | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| No washing  | No washing|none | No washing |
| <0.001 (bdl) Relics of fine Au grains | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| Very Fine Au grain intermixed with medium Au grains; visible | Visible / specks|2-4 | Visible / specks of intermix of medium and very fine grained Au particles observed |
| Traces  of Au; likely insignificant weight | Traces (insignificant mass)|none | Traces (insignificant mass) |
| Characteristically medium grained Au particles  | Recovered|2 | Medium grained Au particles observed |
| Medium grained Au particles | Recovered|2 | Medium grained Au particles observed |
| Relics of fine grined Au particles | Relics|3 | Relics of fine grained Au particles observed |
| Specks of visible Au particles | Visible / specks|none | Visible / specks |
| <0.001 (bdl); Submicroscopic Au specks observed, relics of fine grained Au particles. | Below detection (<0.001 g/m³, insignificant mass)|3-5 | Below detection (<0.001 g/m³, insignificant mass) -- intermix of fine and submicroscopic (flour) grained Au particles observed |
| <0.001 (bdl); Nil, no visible Au specks observed | Nil / no Au observed|none | Nil / no Au observed |
| Relics of medium grained Au Particles | Relics|2 | Relics of medium grained Au particles observed |
| ver fined grained Au observed | Recovered|3 | Fine grained Au particles observed |
| Relics of fine grained Au particles observed | Relics|3 | Relics of fine grained Au particles observed |
| <0.001 (bdl)- Relics of fine grained Au particles observed | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| <0.001 (bdl) - No Au recovered | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| Relics of fine Au particles observed | Relics|3 | Relics of fine grained Au particles observed |
| <0.001 (bdl) traces of Au observed | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| fine-medium grain Au observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| Relics of coarse Au particles observed | Relics|1 | Relics of coarse grained Au particles observed |
| Coarse-medium grained Au particles oberserved | Recovered|1-2 | Intermix of coarse and medium grained Au particles observed |
| Fine-medium grained Au particles observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| <0.001 (bdl) relics of Au observed | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| Relics of fine grained Au particles | Relics|3 | Relics of fine grained Au particles observed |
| <0.001 (bdl) -Traces of Au | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| No washing | No washing|none | No washing |
| Relics of fine grained Au particles recovered | Relics|3 | Relics of fine grained Au particles observed |
| Relics of fine-medium grained Au psrticles recovered | Relics|2-3 | Relics of intermix of medium and fine grained Au particles observed |
| <0.001 (bdl) No traces of Au particles recovered | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| <0.001 (bdl) Traces of Au partiicles recovered | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| <0.001 (bdl) No trace of Au particle recovered | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| <0.001 (bdl) Specs of Au particles recovered - insignificant mass | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| <0.001 (bdl) No visible spec recovered - Nil | Nil / no Au observed|none | Nil / no Au observed |
| visibly very fine-medium grained Au particles observed | Recovered|2-3-4 | Intermix of medium and fine and very fine grained Au particles observed |
| visibly very fine grained Au particles observed | Recovered|4 | Very fine grained Au particles observed |
| Medium-coarse grained Au particles observed and recovered - Nuggety | Recovered|1-2 | Intermix of coarse and medium grained Au particles observed |
| Intermix of coarse, medium and fine grains of Au recovered | Recovered|1-2-3 | Intermix of coarse and medium and fine grained Au particles observed |
| Fine-medium grained Au particles recovered | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| Fine grained Au particles recovered | Recovered|3 | Fine grained Au particles observed |
| Relics of medium grained Au particles recovered | Relics|2 | Relics of medium grained Au particles observed |
| <0.001 (bdl) Relics of medium grained Au particles recovered | Below detection (<0.001 g/m³, insignificant mass)|2 | Below detection (<0.001 g/m³, insignificant mass) -- medium grained Au particles observed |
| <0.001 (bdl) Specks of fine grained Au particles recovered - insignificant mass | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| Fine grained Au particles observed | Recovered|3 | Fine grained Au particles observed |
| intermix of fine-medium grained Au particles | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| Relics of medium grained Au particles observed | Relics|2 | Relics of medium grained Au particles observed |
| Traces of fine grained Au particles observed - insignificant mass | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| Traces of fine grained u particles observed - insignificant mass | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| Traces of fine grained u particles observed | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| fine grained Au particles observed | Recovered|3 | Fine grained Au particles observed |
| fine-medium grained Au particles observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| Medium to coarse grained Au particles obsserved | Recovered|1-2 | Intermix of coarse and medium grained Au particles observed |
| intermix of fine-relics of medium grained Au particles observed | Relics|2-3 | Relics of intermix of medium and fine grained Au particles observed |
| intermix of fine, medium and coarse grained Au particles observed | Recovered|1-2-3 | Intermix of coarse and medium and fine grained Au particles observed |
| Traces of fine grained Au recovered - insignificant mass | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| intermix of fine and medium grained Au particles | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| intermix of fine and relics of medium grained Au particles | Relics|2-3 | Relics of intermix of medium and fine grained Au particles observed |
| intermix of fine, medium and coarse grained Au particles | Recovered|1-2-3 | Intermix of coarse and medium and fine grained Au particles observed |
| very fine grained Au particles | Recovered|4 | Very fine grained Au particles observed |
| fine with relic of medium grained Au particles | Relics|2-3 | Relics of intermix of medium and fine grained Au particles observed |
| relics of fine grained Au particles | Relics|3 | Relics of fine grained Au particles observed |
| relics of fine grained Au particles observed | Relics|3 | Relics of fine grained Au particles observed |
| intermix of fine grained and medium grained Au particles | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| intermix of fine and meium grained Au particles observed | Recovered|3 | Fine grained Au particles observed |
| intermix of fine grained and relics of medium grained Au paticles observed | Relics|2-3 | Relics of intermix of medium and fine grained Au particles observed |
| traces of fine grained Au particles observed - insignificant mass | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| intermix of fine and medium grained Au particles observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
|  fine grained Au particles observed - insignificant mass | Recovered|3 | Fine grained Au particles observed |
| fine grained Au particles | Recovered|3 | Fine grained Au particles observed |
| <0.001 (bdl); traces of fine grained Au observed - insignificant mass | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| one coarse grained Au particles and relics of fine grained Au observed | Relics|1-3 | Relics of intermix of coarse and fine grained Au particles observed |
| <0.001 (bdl); traces of very fine grained Au particles observed - insignificant mass | Below detection (<0.001 g/m³, insignificant mass)|4 | Below detection (<0.001 g/m³, insignificant mass) -- very fine grained Au particles observed |
| <0.001 (bdl);  relics of fine grained Au particles observed | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| traces of very fine grained Au particles observed | Traces (insignificant mass)|4 | Traces (insignificant mass) of very fine grained Au particles observed |
| traces | Traces (insignificant mass)|none | Traces (insignificant mass) |
| trace of Au particles observed | Traces (insignificant mass)|none | Traces (insignificant mass) |
| traces of very fine grained Au particles observed - insignificant mass | Traces (insignificant mass)|4 | Traces (insignificant mass) of very fine grained Au particles observed |
| <0.001 (bdl);  fine grained Au particles observed | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| <0.001 (bdl);  traces of very fine grained Au particles observed - insignificant mass | Below detection (<0.001 g/m³, insignificant mass)|4 | Below detection (<0.001 g/m³, insignificant mass) -- very fine grained Au particles observed |
| intermix of fine and relics of medium grained Au particles observed | Relics|2-3 | Relics of intermix of medium and fine grained Au particles observed |
| <0.001 (bdl); Traces of Au particles observed | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| intermix of very fine grained and medium grained Au particles observed | Recovered|2-4 | Intermix of medium and very fine grained Au particles observed |
| fine grained Au particles oobserved | Recovered|3 | Fine grained Au particles observed |
| relics f fine grained Au particles observed | Relics|3 | Relics of fine grained Au particles observed |
| Traces of fine grained Au particles observed | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| traces of fine grained Au particles observed | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| <0.001 (bdl)- traces: insignificant mass | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| traces of Au particles observed | Traces (insignificant mass)|none | Traces (insignificant mass) |
| <0.001 (bdl) - traces: insignificant mass | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| <0.001 (bdl): traces of very fine grained Au particles observed - insignificant mass | Below detection (<0.001 g/m³, insignificant mass)|4 | Below detection (<0.001 g/m³, insignificant mass) -- very fine grained Au particles observed |
| <0.001 (bdl):relics of fine grained Au particles observed | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| <0.001 (bdl):Nil - below detectetion limit | Nil / no Au observed|none | Nil / no Au observed |
| <0.001 (bdl):Traces | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| Traces of Au observed; insignificant mass | Traces (insignificant mass)|none | Traces (insignificant mass) |
| relics of fine grained Au particles observed; insignificant mass | Relics|3 | Relics of fine grained Au particles observed |
| <0.001 (bdl);traces of fine grained Au particles observed - insignificnt mass | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| <0.001 (bdl);relics of medium grained Au particles observed; insignificant mass | Below detection (<0.001 g/m³, insignificant mass)|2 | Below detection (<0.001 g/m³, insignificant mass) -- medium grained Au particles observed |
| <0.001 (bdl);traces of very fine grained Au particles obeserved; insignificant mass | Below detection (<0.001 g/m³, insignificant mass)|4 | Below detection (<0.001 g/m³, insignificant mass) -- very fine grained Au particles observed |
| <0.001 (bdl);traces of very fine grained Au particles obeserved; insignificant mass - Nil | Below detection (<0.001 g/m³, insignificant mass)|4 | Below detection (<0.001 g/m³, insignificant mass) -- very fine grained Au particles observed |
| <0.001 (bdl);traces of Au recovered | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| fine courses of Au traces recovered | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| fine courses of Au recovered | Recovered|3 | Fine grained Au particles observed |
| fine Au recovered | Recovered|3 | Fine grained Au particles observed |
| few specs with some fine Au recovered | Recovered|3 | Fine grained Au particles observed |
| <0.001 (bdl);fine Au recovered | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| Traces/Nil Au recovered | Traces (insignificant mass)|none | Traces (insignificant mass) |
| Fine Au recovered | Recovered|3 | Fine grained Au particles observed |
| Traces of Au recovered | Traces (insignificant mass)|none | Traces (insignificant mass) |
| <0.001 (bdl)-Nil; no traces of Au observed | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| <0.001 (bdl)traces of fine Au particles observed - insiginificant mass | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| <0.001 (bdl); No Au particles observed | Below detection (<0.001 g/m³, insignificant mass)|none | Below detection (<0.001 g/m³, insignificant mass) |
| Traces of Au particles observed | Traces (insignificant mass)|none | Traces (insignificant mass) |
| Nil | Nil / no Au observed|none | Nil / no Au observed |
| <0.001 (bdl)traces of fine Au particles observed | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| <0.001 (bdl)relics of fine Au particles observed  | Below detection (<0.001 g/m³, insignificant mass)|3 | Below detection (<0.001 g/m³, insignificant mass) -- fine grained Au particles observed |
| 1 Coarse grain with specks of fine Au grains  | Visible / specks|1-3 | Visible / specks of intermix of coarse and fine grained Au particles observed |
| 1 coarse grain with 2 specks of Au particles observed | Visible / specks|1 | Visible / specks of coarse grained Au particles observed |
| 1 coarse grained particle with specks of fine grained Au particles observed | Visible / specks|1-3 | Visible / specks of intermix of coarse and fine grained Au particles observed |
| elics of fine grained observed | Relics|3 | Relics of fine grained Au particles observed |
| fine grained observed | Recovered|3 | Fine grained Au particles observed |
| intermix of fine and medium grained observed- 1 coarse Au particles included | Recovered|1-2-3 | Intermix of coarse and medium and fine grained Au particles observed |
| relics of fine grained Au observed | Relics|3 | Relics of fine grained Au particles observed |
| fine grained Au particles-1 coarse Au grain observed | Recovered|1-2-3 | Intermix of coarse and medium and fine grained Au particles observed |
| intermix of fine and medium grained Au particles-1 coarse Au grain observed | Recovered|1-2-3 | Intermix of coarse and medium and fine grained Au particles observed |
| intermix of fine, medium and coarse grained of Au particles observed | Recovered|1-2-3 | Intermix of coarse and medium and fine grained Au particles observed |
|  intermix of fine, medium and coarse grained of Au particles observed | Recovered|1-2-3 | Intermix of coarse and medium and fine grained Au particles observed |
| fine grained of Au particles observed | Recovered|3 | Fine grained Au particles observed |
| relics of fine grained of Au particles observed | Relics|3 | Relics of fine grained Au particles observed |
| Traces of Au observed- Insignificant mass | Traces (insignificant mass)|none | Traces (insignificant mass) |
|  intermix of fine, medium and coarse grained Au observed | Recovered|1-2-3 | Intermix of coarse and medium and fine grained Au particles observed |
|  intermix of fine and medium grains of Au particles observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| fine grained Au with 1 coarse Au particles | Recovered|1-3 | Intermix of coarse and fine grained Au particles observed |
| Traces of fine grained Au particles observed- Insignificant mass | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| Traces of fine grained Au particles- significant mass | Traces (significant mass)|3 | Traces (significant mass) of fine grained Au particles observed |
|  Traces of fine grained Au particles- significant mass | Traces (significant mass)|3 | Traces (significant mass) of fine grained Au particles observed |
| races of Au particles observed- Insignificant mass | Traces (insignificant mass)|none | Traces (insignificant mass) |
| intermix of fine and coarse grained Au particles observed | Recovered|1-3 | Intermix of coarse and fine grained Au particles observed |
| Traces of Au particles observed- Insignificant mass | Traces (insignificant mass)|none | Traces (insignificant mass) |
| Traces of fine grained Au particles | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| Traces of Au particles | Traces (insignificant mass)|none | Traces (insignificant mass) |
| relics of of Au particles observed | Relics|none | Relics |
|  relics of of Au particles observed | Relics|none | Relics |
| Nil; No Au recovered | Nil / no Au observed|none | Nil / no Au observed |
| Remarks:  Traces of fine grained Au particles | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| Remarks:  intermix of fine, medium and coarse grained Au particles observed | Recovered|1-2-3 | Intermix of coarse and medium and fine grained Au particles observed |
| Remarks:  intermix of fine and coarse grained Au particles | Recovered|1-3 | Intermix of coarse and fine grained Au particles observed |
| intermix of fine and medium grained Au particles - 1 coarse particle observed | Recovered|1-2-3 | Intermix of coarse and medium and fine grained Au particles observed |
| Traces of fine grained Au | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| relics of a coarse grained Au | Relics|1 | Relics of coarse grained Au particles observed |
|  Traces of fine grained Au | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| elic of fine grained Au observed | Relics|3 | Relics of fine grained Au particles observed |
| Traces of grained Au observed- significant mass | Traces (significant mass)|none | Traces (significant mass) |
| Speck of Au- significant mass | Visible / specks|none | Visible / specks |
| intermix fine and medium grained Au observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| Traces of fine grained Au observed: Insignificant mass | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
|  relics of fine grained Au observed | Relics|3 | Relics of fine grained Au particles observed |
|  intermix of fine and medium grained Au particles | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
|  relics of fine grained Au particles | Relics|3 | Relics of fine grained Au particles observed |
|  Relics of fine grained Au | Relics|3 | Relics of fine grained Au particles observed |
|  Traces of Au - significant mass | Traces (significant mass)|none | Traces (significant mass) |
|  intermix of fine and medium grained Au particles observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| intermix of fine and medium grained  Au particles observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| relics of fine and grained  Au particles observed | Relics|3 | Relics of fine grained Au particles observed |
|  relics of fine and grained  Au particles observed | Relics|3 | Relics of fine grained Au particles observed |
| Traces of fine and grained  Au particles observed | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| Intermix of fine and  medium grained  Au particles observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
|  intermix of fine and medium grained  Au particles observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| Traces of  Au particles observed | Traces (insignificant mass)|none | Traces (insignificant mass) |
| fine  grains of Au particles observed | Recovered|3 | Fine grained Au particles observed |
| intermix of fine and medium grains of Au particles observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| 2 coarse grains with relics of fine grained  Au particles observed | Relics|1-3 | Relics of intermix of coarse and fine grained Au particles observed |
| relics of fine and medium grained  Au particles observed | Relics|2-3 | Relics of intermix of medium and fine grained Au particles observed |
|  relics of fine grained  Au particles observed | Relics|3 | Relics of fine grained Au particles observed |
| Traces of fine grained  Au particles observed | Traces (insignificant mass)|3 | Traces (insignificant mass) of fine grained Au particles observed |
| relics of fine grained  Au particles observed | Relics|3 | Relics of fine grained Au particles observed |
| Traces grained Au particles observed | Traces (insignificant mass)|none | Traces (insignificant mass) |
|  fine grained Au particles observed | Recovered|3 | Fine grained Au particles observed |
| fine of Au particles observed | Recovered|3 | Fine grained Au particles observed |
| fine grained  Au particles observed | Recovered|3 | Fine grained Au particles observed |
| elics of Au particles observed | Relics|none | Relics |
| Intermix of fine and medium grained Au particles observed | Recovered|2-3 | Intermix of medium and fine grained Au particles observed |
| relics of coarse grained Au particles observed | Relics|1 | Relics of coarse grained Au particles observed |
| relcis of fine grained Au particles observed | Relics|3 | Relics of fine grained Au particles observed |
|  relics of fine grained Au particles observed | Relics|3 | Relics of fine grained Au particles observed |
