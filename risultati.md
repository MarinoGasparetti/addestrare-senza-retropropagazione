# Risultati completi

Tutte le tabelle, prova per prova. Il riassunto e le figure stanno nel [README](README.md).

Le prove sono del 15, 16 e 17 dicembre 2026. Ogni numero è una corsa sola, con un seme solo.

## Il banco di prova

| Cosa | Valore |
|---|---|
| Modello | Transformer che prevede il token dopo: 4 blocchi da 128 numeri, 4 teste, contesto 64, 1.325.824 parametri |
| Testi | italiani: frasi brevi (tatoeba), discorsi (ted2020), fiabe (fairytaleqa). Un testo ogni 100 resta fuori: è quello mai visto |
| Token | 4.096, imparati dal testo. Tokenizer e token sono quelli del Transformer di base ([transformer-numpy-cpu](https://github.com/MarinoGasparetti/transformer-numpy-cpu)) |
| Correzione | 16 finestre da 64 token lette insieme, poi i pesi si ritoccano. 10.000 correzioni = 10,2 milioni di token letti |
| Passo | sale in 100 correzioni a 0,001, poi scende a mezzo coseno fino a 0,0001. Tirata verso zero 0,1, taglio della correzione a 1 |
| Misura | bit a token e token indovinati su 40 gruppi di finestre mai viste, sempre le stesse |
| Macchine | mini PC, 4 fili (uno per nucleo vero), Python con numpy. Nessuna GPU |

«Bit» è quanto era inatteso il token vero, in media: meno è meglio. Un bit in meno vuol dire probabilità doppia sul token giusto.

La prova si ripete uguale: il classico ha dato 6,868 bit su due corpi diversi, e di nuovo il giorno dopo.

## 1. Quattro cambi, uno alla volta e insieme — `1_paradigm`, 2.000 correzioni

Base: una copia del Transformer classico. I quattro cambi:

1. **Direct Feedback Alignment** (`learn(way="dfa")`). e = pendenza dell'errore rispetto ai punteggi. Il blocco in cima riceve la pendenza vera. Ogni altro blocco riceve subito δ = e·B, con B fissa e a caso (vocabolario × larghezza, divisa per √vocabolario), come pendenza della sua uscita, e si corregge dentro di sé. Ai token d'ingresso arriva e·B₀. La calibrazione delle matrici B con la retropropagazione (GrAPE) non è stata fatta.
2. **Adafactor** (`optimizer.Adafactor`). Il secondo momento di una matrice sta in due vettori, uno per le righe e uno per le colonne: v̂ = r·cᵀ / media(r). Nessun primo momento. La correzione si taglia se la sua ampiezza media passa 1. Stesso passo e stessa tirata verso zero di AdamW.
3. **Rango basso** (`layers.LowRank`). Tutte le matrici dei blocchi diventano W = U·V con rango 32, un quarto della larghezza. La sparsità strutturata (una regola che sposta i collegamenti, come RigL) non è stata fatta.
4. **Errore locale** (`learn(way="local")`). Ogni blocco prevede il prossimo token dalla sua uscita, con una norma sua e la tabella dei token, che è la stessa per tutti. La pendenza non passa al blocco sotto. Forward-Forward non è stato fatto: servono esempi negativi.

`check.py` controlla tutto in pochi secondi su un modello minuscolo: pendenze vere con matrici piene e a rango basso; dfa e local danno le pendenze vere in cima e diverse sotto; local è giusto sul suo errore; la squadra di fili dà gli stessi numeri di un filo solo; Adafactor tiene righe più colonne e un suo passo abbassa l'errore.

| Modo | Bit | Contro il classico | Indovinati | Parametri | Numeri dell'ottimizzatore | Token/s |
|---|---:|---:|---:|---:|---:|---:|
| classico | 6,868 | — | 18,2% | 1.325.824 | 2.653.184 | 10.971 |
| errore locale | 6,789 | −0,079 | 18,4% | 1.325.824 | 2.653.184 | 5.616 |
| Adafactor | 6,951 | +0,083 | 17,8% | 1.325.824 | 20.288 | 10.162 |
| rango 32 | 7,077 | +0,208 | 16,9% | 801.536 | 1.604.608 | 12.891 |
| errore locale + Adafactor + rango | 7,025 | +0,157 | 17,1% | 801.536 | 21.312 | 5.891 |
| DFA | 9,055 | +2,187 | 9,6% | 1.325.824 | 2.653.184 | 9.078 |
| DFA + Adafactor + rango | 9,502 | +2,634 | 8,6% | 801.536 | 21.312 | 9.699 |

Cosa dice:

- L'errore locale batte la retropropagazione di 0,079 bit in questa prova breve. Il punto 2 mostra che non regge.
- È più lento, 5.616 token al secondo contro 10.971: ogni blocco calcola la sua uscita su tutti i 4.096 token, quattro volte il lavoro della tabella. I blocchi però non si aspettano: quel lavoro si potrebbe dividere. Non provato.
- Adafactor costa 0,083 bit e tiene 130 volte meno numeri di AdamW.
- Rango 32: 40% di parametri in meno, 18% di velocità in più, 0,208 bit in più.
- DFA fallisce: il segnale a caso non insegna ai blocchi sotto.

## 2. Prova lunga: A, B, C, D — `1_paradigm`, 10.000 correzioni

Non più quattro cambi insieme, ma quattro combinazioni scelte:

| Modo | Cos'è |
|---|---|
| A | errore locale + Adafactor |
| B | A + rango basso ovunque |
| C | A + rango basso solo nella rete di ogni blocco (due terzi dei pesi del blocco); l'attenzione resta piena |
| D | errore locale con obiettivi condivisi fra blocchi vicini (`learn(way="local2")`) + Adafactor: la pendenza di ogni errore scende anche nel blocco sotto e lì si ferma. Ogni blocco impara dal suo errore e da quello del blocco sopra |

In C il rango basso sta nella rete e non nell'attenzione per un timore non misurato: che le relazioni fra i posti siano il pezzo più sensibile.

Un corpo per modo, stesse letture per tutti. C e D hanno girato su corpi con un processore diverso (i7-6700T): i loro token al secondo non si confrontano con gli altri, i bit sì.

| Modo | Bit | Contro il classico | Indovinati | Parametri | Numeri dell'ottimizzatore | Token/s | Minuti |
|---|---:|---:|---:|---:|---:|---:|---:|
| classico | 5,738 | — | 27,1% | 1.325.824 | 2.653.184 | 10.899 | 15,7 |
| D | 5,824 | +0,086 | 26,0% | 1.325.824 | 20.288 | 3.599* | 47,4 |
| A | 5,883 | +0,145 | 25,3% | 1.325.824 | 20.288 | 5.439 | 31,4 |
| C | 6,122 | +0,384 | 23,6% | 965.376 | 20.800 | 4.336* | 39,4 |
| B | 6,215 | +0,477 | 22,2% | 801.536 | 21.312 | 5.854 | 29,2 |

\* processore diverso, tempi non confrontabili.

Cosa dice:

- Il vantaggio dell'errore locale a 2.000 correzioni era della partenza. A lungo andare vince il classico. Il distacco di A cresce: 0,11 a 4.000 correzioni, 0,13 a 8.000, 0,145 a 10.000.
- D è il migliore dei nuovi: 0,086 contro 0,145 di A. Più i blocchi si parlano, più ci si avvicina al classico.
- Il rango basso costa caro a lungo andare: +0,33 bit di B su A. Solo nella rete +0,24 (C su A), con il 27% di parametri in meno.
- L'errore locale va a metà velocità del classico: 5.439 token al secondo contro 10.899.

Da chiarire:

- Adafactor da solo non è stato misurato a 10.000 correzioni, e nemmeno l'errore locale con AdamW. A mette insieme i due: quanto del suo distacco venga dall'uno e quanto dall'altro non si sa.
- Il distacco di A a 2.000 correzioni non è scritto.

## 3. Nucleo più memoria a righe — `2_autocorrection_0.1`, 10.000 correzioni

L'idea di fondo: un modello che si corregge dopo l'addestramento. Chi lo usa dice solo «hai sbagliato»; il modello cerca la cosa giusta a una fonte esterna e ritocca solo il pezzo che ha risposto, senza rifare l'addestramento. Per questo il sapere deve stare in righe che si possono indirizzare. Qui c'è soltanto il primo passo, l'architettura; la correzione mirata non è stata costruita.

Nel penultimo blocco la rete è sostituita da una memoria a chiavi divise in due metà (product-key memory, Lample e altri, 2019): 256 chiavi per metà, quindi 256² = 65.536 righe da 128 numeri. Ogni token cerca fra 512 chiavi e legge le 8 righe migliori, pesate con una softmax. Il nucleo impara come il classico, con retropropagazione e AdamW. Le righe (`memory.Rows`) si correggono solo se sono state lette, con un numero di scala per riga, senza tirata verso zero: una riga non letta non cambia.

Il classico di questa cartella è lo stesso del punto 2, uguale al bit nei punteggi e nelle pendenze.

| Correzioni | Classico | Con le righe | Righe lette almeno una volta |
|---:|---:|---:|---:|
| 125 | 9,090 | 9,077 | 32,2% |
| 500 | 7,741 | 7,693 | 33,8% |
| 1.000 | 7,259 | 7,188 | 34,8% |
| 4.000 | 6,221 | 6,195 | 37,4% |
| 8.000 | 5,818 | 5,803 | 38,3% |
| 10.000 | 5,738 | 5,724 | 38,4% |

Cosa dice:

- Con le righe va un poco meglio del classico a ogni punto: −0,014 bit a 10.000 correzioni, indovinati uguali (27,1%), con un nucleo più piccolo (1,24 milioni di parametri contro 1,33).
- La memoria è usata male. Lette almeno una volta solo il 38,4% delle righe, appena più del 32% della partenza. Metà di tutte le letture va a 148 righe su 65.536. Poche righe tuttofare, non un sapere sparso: correggere una di quelle 148 toccherebbe metà di ciò che il modello scrive.
- Velocità: 5.121 token al secondo contro 10.899 del classico. Durata 33,3 minuti.

Da chiarire: perché poche righe vincono sempre. La domanda e le chiavi convergono sulle stesse; nell'articolo c'è una norma sulla domanda, qui no. E il numero 8 (righe lette a token) è scelto a mano.

## 4. Norma, sparsemax, schedario grande, ricerca sulla grafica — `3_autocorrection_0.2`, 10.000 correzioni

Cambi rispetto al punto 3:

- una norma (LayerNorm) sulla domanda;
- sparsemax (Martins e Astudillo, 2016) sulle coppie di chiavi, al posto di «le 8 migliori più softmax»: quante righe leggere lo decidono i punteggi;
- 2.048² = 4.194.304 righe (2,1 GB);
- 32 candidate per metà come tetto di calcolo. Si conta quante volte il tetto taglia: una coppia lasciata fuori che poteva entrare;
- la ricerca fra le 4.096 chiavi si può fare sul processore o sulla grafica integrata (programma di calcolo OpenGL ES, scheda aperta senza schermo). Il modo `auto` misura le due all'inizio e tiene la più svelta.

Prima misura, ricerca di 256 token fra 4.096 chiavi: processore 2,46 ms, grafica 15,09 ms. I punteggi sono gli stessi (scarto 2e-6).

| Ricerca | Bit | Indovinati | Righe lette | Metà delle letture in | Righe a token | Tagliati dal tetto | Secondi a cercare | Token/s | Minuti |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sulla grafica | 5,732 | 26,9% | 1,6% | 50 righe | 2,4 (massimo 21) | 0,00% | 1.391 | 3.823 | 44,6 |
| sul processore | 5,729 | 27,2% | 1,6% | 45 righe | 2,4 (massimo 21) | 0,00% | 151 | 4.262 | 40,0 |
| classico | 5,738 | 27,1% | — | — | — | — | — | 10.899 | 15,7 |
| punto 3 | 5,724 | 27,1% | 38,4% di 65.536 | 148 righe | 8 | — | — | 5.121 | 33,3 |

Cosa dice:

- Qualità uguale: 5,73 bit, dentro il rumore fra il punto 3 e il classico. Lo schedario 64 volte più grande non ha dato niente.
- La concentrazione è peggiorata: metà delle letture in 45–50 righe su 4,2 milioni; il 98,4% delle righe non è mai stato letto. Norma e sparsemax non bastano.
- Sparsemax decide da sé circa 2 righe a token, fino a 21. Il tetto di 32 candidate non taglia mai.
- La grafica perde 9 volte sulla ricerca: 1.391 secondi contro 151. Il programma è ingenuo: ogni filo della grafica rilegge la domanda dalla memoria, senza blocchi, e 4 MB di punteggi tornano indietro a ogni ricerca. La scelta delle migliori andrebbe fatta sulla grafica. Vale la lezione di [mini-pc-misure-cpu-igpu](https://github.com/MarinoGasparetti/mini-pc-misure-cpu-igpu): non si giudica la grafica da un programma ingenuo.

Lettura: le chiavi si sono messe d'accordo su poche righe che contano molto; le altre restano a caso e non vengono mai scelte, perché niente spinge a esplorarle. Rimedi pensati e non provati: chiavi che si spostano verso le domande non servite, rumore sulla scelta all'inizio, un costo per le righe troppo lette, righe che nascono solo quando servono.

## 5. Encoder: un codice discreto in mezzo, poi l'ordine delle parole — `4_levels_0.1`, 20.000 correzioni

Da qui il compito cambia. Non più prevedere il token dopo, ma riempire un buco: si nasconde un token e il modello legge 16 token a sinistra e 16 a destra. Sono correzioni da 256 buchi. Riferimento: la sola frequenza dei token, senza leggere niente, dà 9,912 bit.

### 5.1 `encoder_0.1.py`: i codici

Ciò che il modello capisce del buco (128 numeri, vettore lungo 1) diventa un solo codice, il più simile fra quelli di un elenco. Dal codice soltanto si vota il token. L'elenco cresce da sé: nasce un codice quando passare dal codice fa perdere in media almeno 1 bit rispetto al voto diretto, là dove si perde di più. È una quantizzazione vettoriale con elenco che cresce. Riferimento: il modo «continuo», senza codici.

Regole di nascita provate in piccolo, su un testo finto di 50 token in giro:

| Regola | Esito |
|---|---|
| nasce se la somiglianza col codice più vicino è sotto 0,5 | ciò che è capito è tutto simile: nascono 2–7 codici e si ferma |
| nasce se il buco peggiore perde almeno 1 bit | senza voto diretto la perdita non si vede: 1 codice. Con il voto diretto ne nasce uno a ogni passo: 1.498 in 1.500 passi, usati 226 |
| nasce sulla perdita media (tenuta) | 88 codici per 50 token, poi si ferma; 95,7% di giusti contro 96,2% del continuo |

Sul testo vero:

| Modo | Bit | Giusti | Codici | Buchi/s | Minuti |
|---|---:|---:|---:|---:|---:|
| continuo | 9,706 | 6,7% | — | 4.866 | 17,5 |
| codici | 10,004 | 2,8% | 1 | 3.269 | 26,1 |

Fallito. Il continuo sa poco più della frequenza dei token, e con i codici ne nasce uno solo, che vota «. , di che e». La prima diagnosi dava la colpa alla media dei 32 token. Era sbagliata: nel punto 5.2 la stessa media arriva a 4,735 bit. La colpa era di ciò che vota: un vettore tenuto lungo 1 con pesi d'uscita piccolissimi (scarto 1/√128), quindi voti quasi piatti. Il testo finto era troppo facile e non l'aveva mostrato.

### 5.2 `encoder_0.2.py`: sei modi di leggere i token attorno

Solo il modo continuo. Cambia soltanto come i 32 token attorno diventano un vettore:

| Modo | Come |
|---|---|
| A | media, ogni token ritoccato dalla sua posizione |
| B | pesatura per distanza exp(−distanza/τ), con τ imparato |
| C | sinistra e destra separate, media per lato |
| D | sinistra e destra separate, ognuna pesata per distanza |
| E | come D, ma il peso lo decide anche il token: attenzione verso il buco |
| F | pesi propri per ogni posizione (rete a finestra, Bengio e altri, 2003) |

Le colonne d1, d2, d4 dicono quanti bit si perdono nascondendo i token a quella distanza dal buco. «Rari» sono i token fuori dai più frequenti che coprono il 90% del testo.

| Modo | Bit | Giusti | Bit sui rari | Giusti sui rari | Solo sinistra | Solo destra | d1 | d2 | d4 | Buchi/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A media | 4,735 | 34,9% | 6,482 | 24,5% | 7,939 | 7,854 | +6,27 | +0,21 | +0,01 | 4.762 |
| B pesatura | 5,200 | 32,6% | 6,994 | 23,6% | 8,240 | 8,255 | +5,76 | +0,67 | +0,00 | 4.941 |
| C lati | 8,186 | 13,8% | 12,241 | 0,2% | 9,346 | 9,828 | +2,88 | +1,20 | +0,91 | 4.798 |
| D lati + pesatura | 4,194 | 39,8% | 5,966 | 27,0% | 7,957 | 7,623 | +7,00 | +0,17 | +0,00 | 4.925 |
| E attenzione | 4,140 | 40,1% | 6,003 | 25,1% | 8,394 | 8,143 | +7,77 | +0,29 | +0,02 | 4.616 |
| F pesi per posto | 4,296 | 38,6% | 6,179 | 25,5% | 8,387 | 8,772 | +6,39 | +0,53 | +0,06 | 4.312 |

Cosa dice:

- Tutti tranne C usano l'ordine delle parole. E e D sono i migliori: E di 0,05 bit, D meglio sui rari e più semplice. Il τ imparato vale circa 0,6–0,7.
- C, senza pesatura, non impara la distanza: sui rari 0,2%.
- Quasi tutto viene dai due vicini: d1 vale 6–8 bit, d2 meno di 0,7, oltre 3 posti circa zero. Sinistra e destra insieme valgono molto più della somma: circa 7,9 bit da sole, 4,2 insieme. Il contesto largo non è usato.

## 6. Il blocco delle comodità — `5_encoder_0.2`, 20.000 correzioni

Il problema visto nel punto 5.2: il modello guarda vicino perché nel compito basta, e così non impara a usare il testo lontano. Primo tentativo: impedirglielo via codice.

`hiding.py`: per ogni buco si prende a caso u fra 0 e 1 e si nascondono i posti più guardati dal modello (i pesi della sua attenzione), dal più guardato in giù, finché coprono u dello sguardo. Sempre almeno il primo. Nessun numero fisso. L'encoder è il modo E.

Primo segno, a 2.000 correzioni: il blocco nasconde in media 10,2 posti su 32; 9,565 bit contro 7,043 del libero.

| Modo | Bit | Giusti | Rari | Bit col blocco acceso | d1 | d2 | Sguardo a distanza 1 / 2 / 3–4 / 5–8 / 9–16 | Posti nascosti alla fine |
|---|---:|---:|---|---:|---:|---:|---|---:|
| libero | 4,140 | 40,1% | 6,003 / 25,1% | 11,169 | +7,77 | +0,29 | 65% / 11% / 9% / 7% / 8% | — |
| blocco | 7,588 | 16,6% | 9,896 / 6,8% | 7,899 | +0,75 | +0,15 | 84% / 7% / 3% / 3% / 3% | 4,4 su 32 |

Il blocco è stato aggirato. Il modello ha imparato a mettere l'84% dello sguardo sul vicino, che gli viene sempre nascosto: un'esca. Con lo sguardo tutto lì, il blocco toglie solo quel posto (i nascosti scendono da 10,2 a 4,4) e il modello lavora con il resto. Ma non impara mai a usare il vicino (d1 +0,75 contro +7,77), e sul testo intero va molto peggio.

Causa: il blocco segue ciò che il modello dichiara di guardare, cioè l'attenzione, che controlla lui; non ciò su cui si appoggia davvero. E un posto è sempre nascosto: il modello non vede mai il testo intero.

Rimedi pensati e non provati: scegliere cosa nascondere da quanto costa toglierlo, che il modello non può truccare; lasciare che a volte non si nasconda niente. Scartata prima di provarla anche una misura a informazione mutua condizionata: se il lontano è già contenuto nei vicini conferma la scorciatoia, e costa.

## 7. Buchi lunghi e due giri di attenzione — `6_encoder_0.3`, 20.000 correzioni

Il principio che ne esce: un comportamento non si blocca via codice, si induce cambiando il compito. Tre cause della scorciatoia e tre risposte:

1. con il buco di un token il compito si risolve coi vicini → buchi lunghi: un pezzo di lunghezza a caso fra 1 e 16 in un punto a caso. Dentro il pezzo i vicini non ci sono. Sceglie il caso, il modello non può truccare niente;
2. un meccanismo che legge i segnali del modello viene aggirato → nessun meccanismo;
3. nel modo E la domanda di ogni lato è fissa → due giri di attenzione in tutte e due le direzioni: la domanda nasce da ciò che c'è in ogni posto.

Encoder: finestra di 33 token; i token nascosti sono un solo vettore «buco», imparato; 2 giri da 128 con 4 teste e rete ×4; voto solo nei posti nascosti; Adam con taglio a 1. 1,45 milioni di parametri.

Due modi: `uno` (un solo token nascosto al centro, il compito del punto 6) e `pezzi` (buchi lunghi). L'esame è lo stesso per tutti e due.

| Misura | `uno` | `pezzi` |
|---|---:|---:|
| Buco di 1 al centro: bit | 4,742 | 7,092 |
| Buco di 1: giusti | 34,3% | 17,6% |
| Rari: bit / giusti | 7,16 / 16,5% | non scritto |
| Pezzo di 2 al centro, bit a token | 11,09 | 7,25 |
| Pezzo di 4 | circa 15,7 | 8,02 |
| Pezzo di 8 | 15,82 | 8,69 |
| Pezzo di 16 | circa 15,7 | 9,15 |
| Bit in più nascondendo anche la distanza 1 | +9,36 | +1,27 |
| distanza 2 | +0,61 | +0,42 |
| distanza 4 | +0,05 | +0,23 |
| distanza 8 | circa 0 | +0,19 |
| distanza 16 | non scritto | +0,98 |
| Vedendo solo i vicini (distanza 1–2) | 5,16 | 8,29 |
| Senza i vicini | 15,04 | 9,00 |
| Minuti | 61,6 | 54,6 |

Cosa dice:

- `uno` è la scorciatoia piena: senza i vicini fa 15,04 bit, peggio della sola frequenza (circa 9,9). Non sa riempire un pezzo.
- `pezzi` dipende molto meno dal vicino (+1,27 contro +9,36) e il lontano gli costa qualcosa (distanza 4 e 8 sopra zero). Ma sul buco di un token sa meno: 7,092 contro 4,742, ed era ancora in discesa (da 7,17 a 7,09 nelle ultime 2.000 correzioni).
- Il +0,98 a distanza 16 è sospetto: due buchi staccati ai bordi non esistono in addestramento, dove il pezzo nascosto è uno solo e contiguo. È una prova fuori dal compito.

Errore di metodo: questi encoder hanno letto 64 finestre per correzione, quelli del punto 6 ne leggevano 256. A pari correzioni hanno visto 1,3 milioni di esempi contro 5,1. Il confronto giusto è a pari esempi: a 1,3 milioni il modo E del punto 6 era a circa 5,2 bit (5,466 alla correzione 4.000, 5,006 alla 6.000). Quindi a pari studio `uno` (4,742) batte il modo E: l'encoder a due giri è buono, e il costo visto in `pezzi` è del compito.

## 8. Quattro corpi, media dei pesi — `6_encoder_0.3/together.py`

Per dare a `pezzi` più esempi senza aspettare un corpo solo: quattro corpi, ognuno con un quarto del testo visto e il suo Adam, 64 finestre per correzione. Ogni 250 correzioni tutti mandano i pesi a tutti e prendono la media (`post.py`). 72.000 correzioni a corpo, 18,4 milioni di finestre in tutto, 3,43 ore.

Risultato sull'esame completo: buco di 1 4,115 bit e 39,9%; rari 5,67 / 29,9%. Pezzi al centro: 4,12 (di 1), 5,42 (di 2), 6,88 (di 4), 8,08 (di 8), 8,82 (di 16). Bit in più nascondendo la distanza 1: +3,10; 2: +0,76; 4: +0,22; 8: +0,18; 16: +0,12. Solo i vicini 4,92; senza i vicini 8,42. Ancora in discesa alla fine: −0,025 nelle ultime 7.200 correzioni.

| Prova | Esempi visti | Buco di 1 | Pezzo di 8 | Senza vicini | Distanza 1 |
|---|---:|---:|---:|---:|---:|
| modo E del punto 6 | 5,1 M | 4,140 | — | — | +7,77 |
| `uno`, 1 corpo | 1,3 M | 4,742 | 15,82 | 15,04 | +9,36 |
| `pezzi`, 1 corpo | 1,3 M | 7,092 | 8,69 | 9,00 | +1,27 |
| `pezzi`, 4 corpi, a 7.200 correzioni | 1,8 M | 7,032 | 8,88 | — | — |
| `pezzi`, 4 corpi, a 21.600 | 5,5 M | 5,126 | 8,42 | — | — |
| `pezzi`, 4 corpi, alla fine | 18,4 M | 4,115 | 8,08 | 8,42 | +3,10 |

Cosa dice:

- La media dei pesi non spreca esempi, per quel che si vede: a 1,8 milioni di esempi i quattro corpi sono dove era un corpo solo a 1,3 (7,03 contro 7,09).
- A pari esempi, circa 5 milioni, `pezzi` resta indietro sul buco di un token: 5,13 contro 4,14. È il prezzo del compito più duro.
- Con 3,6 volte gli esempi `pezzi` passa tutti sul buco di un token e insieme sa riempire pezzi lunghi e usare il lontano. La dipendenza dal vicino risale a +3,10: sapendo di più i vicini tornano utili, ma non sono più l'unica strada.
- A metà corsa i quattro corpi davano numeri un poco diversi (buco di 1 fra 5,08 e 5,13 a 21.600 correzioni): l'esame cadeva fra due medie, e ogni corpo aveva 100 correzioni sue. Non è un guasto.

Prova di scrittura (`look.py`): si nasconde un pezzo di una frase vera mai vista e il modello lo riempie un token alla volta, partendo dal posto di cui è più sicuro.

- Pezzi da 6 token. `uno` scrive ripetizioni senza senso («unun di una nuova nuova»), sicuro al 14–23%. `pezzi` scrive italiano di forma corretta e legato alla frase: «Sembra che [Tom sia molto felice.]», «negli anni '9[0, e dopo, negli] anni '90» dove il vero era «0. Sul finire degli». La forma è giusta, il senso a volte è sbagliato: il vero non è indovinato. Sicuro fino al 45%.
- Pezzi da 12 token. `pezzi` scrive frasi corte giuste in sé ma fuori dal discorso («Non sono molto felice.Non ho una»), e scivola verso le frasi generiche. Lega però i due bordi: chiude le parole con il pezzo di destra («nasc|osto», «E du|ramente») e finisce in modo che la frase a destra continui. Non segue l'argomento. Con un pezzo da 12 restano circa 10 token per lato: pochi per capire di cosa si parla.

La scrittura è stata giudicata a occhio, su poche frasi.

## 9. Loop transformer — `7_loop_transformer_0.1`, 4.000 correzioni

Un giro solo, ripetuto con gli stessi pesi: la profondità la danno i giri e non i pesi (Transformer a pesi condivisi fra gli strati). La domanda, cioè il testo con i buchi, rientra a ogni giro. In addestramento i giri sono 1 + Poisson(3) e la correzione torna indietro solo dagli ultimi 4. Nell'uso il modello gira finché il cambio fra un giro e l'altro si restringe, con un tetto di 256 giri. Compito: `pezzi` del punto 7.

Prove minuscole (testo finto dove ogni token è il precedente più 1, 2 o 3; sola frequenza 8,24 bit):

| Forma | Esito |
|---|---|
| norme sul flusso (norma d'ingresso, unione a matrice, norma a fine giro, guadagno 1) | non impara: 8,24 fisso. Pendenze dei token circa 1e-9. Il flusso ha grandezza 1, attenzione e rete partono a circa 0,02 e annegano |
| guadagno iniziale 0,02 alle norme | con 1 giro impara, con 2 no |
| stato nuovo = stato + Δ(stato + domanda), stato iniziale zero, niente norme sul flusso (tenuta) | su 600 correzioni sembra fermo; su 2.000 esce dalla soglia a circa 600–800 e arriva a 5,69 bit (pezzo di 8: 6,00) |

L'encoder del punto 7 sullo stesso testo finto esce dalla soglia a circa 240 correzioni con 2 blocchi e a circa 300 con 4. Il loop non è rotto: parte più tardi. Giudicarlo dalle prime 600 correzioni era sbagliato.

Corsa vera, 4.000 correzioni (51 minuti):

| Misura | Loop | Encoder del punto 7, `pezzi`, alla stessa correzione |
|---|---:|---:|
| Buco di 1 | 9,634 | 9,532 |
| Pezzo di 8 | 9,615 | 9,546 |

Nell'encoder di confronto, a quella correzione, il passo era ancora alto: lì il passo scendeva su 20.000 correzioni, qui su 4.000.

- A 4.000 correzioni il loop è ancora sulla soglia: la sola frequenza vale circa 9,9 bit, e nascondere il vicino costa +0,015. Non usa il contesto.
- Fissare i giri fra 1 e 64 non cambia niente: 9,71 / 9,63 / 9,61.
- La fermata da sé non scatta mai: 256 giri ovunque. Il cambio fra un giro e l'altro scende come 1/n (0,77; 0,42; 0,22; 0,12; 0,06; 0,03). Lo stato cresce in linea retta, perché ogni giro aggiunge lo stesso Δ; quindi il cambio relativo si restringe sempre e la regola «fermati quando non si restringe più» non può scattare.
- All'esame il programma teneva la memoria di tutti i giri: fino a 64 copie con tutti i conti su 512 finestre: 7,2 GB, con 136 MB liberi. Corretto: senza memoria se non serve, e il modello si salva prima dell'esame lungo.

Sospeso qui. Cosa resta da fare quando si riprende: molte più correzioni, perché 4.000 non bastano a uscire dalla soglia; una regola di fermata misurata sul cambio assoluto o sul voto. Letture fatte solo per estratti, su articoli del 2026 non riletti: i loop diventano instabili se la domanda rientra troppo forte; con pesi condivisi le somme dei giri sono correlate e serve una scala 1/N; i giri a caso danno picchi nell'errore.

## Non fatto

- GrAPE, cioè DFA con le matrici di ritorno calibrate.
- Sparsità strutturata con una regola che sposta i collegamenti (RigL).
- Forward-Forward.
- Adafactor da solo e l'errore locale con AdamW a 10.000 correzioni.
- La correzione mirata delle righe, che era lo scopo della memoria.
- Gli articoli citati nella proposta di partenza non sono stati riletti.
