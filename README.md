# Addestrare un Transformer senza la catena all'indietro: cosa si perde, misurato

La retropropagazione, AdamW e le matrici piene sono nati per la GPU. Qui si tolgono, uno alla volta e poi insieme, a un Transformer piccolo che gira su processori comuni, e si misura quanti bit costa ogni cambio. Il verdetto: sulla prova lunga vince il classico.

Ci sono i programmi, tutte le tabelle e le strade che non hanno funzionato: errore locale per blocco, Direct Feedback Alignment, Adafactor, rango basso, una memoria a righe, encoder che riempiono buchi, l'addestramento su quattro macchine con media dei pesi, un Transformer a giri. Sono tutte tecniche note: di nuovo qui c'è solo la misura.

Fatti fra il 15 e il 17 dicembre 2026.

![Retropropagazione contro errore locale per blocco](figure/schema-errore-locale.svg)

## Parole usate

| Parola | Vuol dire |
|---|---|
| corpo | uno dei mini PC |
| filo | thread |
| scheda, grafica | la grafica integrata nel processore, usata per calcolare |
| classico | retropropagazione + AdamW + matrici piene: il riferimento |
| blocco, rete | uno strato del Transformer (attenzione più rete); la rete è la sua parte feed-forward |
| correzione | un passo di addestramento: si leggono alcune finestre di testo e si ritoccano i pesi |
| pendenza | gradiente |
| bit | quanto era inatteso il token vero, in media, su testi mai visti. Meno è meglio |
| buco, pezzo | uno o più token nascosti che il modello deve riempire |
| vicini | i token a distanza 1 e 2 dal buco |
| riga | un vettore della memoria che si legge e si corregge da solo |

## Le tecniche, con il loro nome

| Qui | Nome in letteratura |
|---|---|
| errore locale per blocco | apprendimento con errori locali (local error signals): ogni strato ha la sua uscita, il gradiente non passa allo strato sotto |
| obiettivi condivisi (D) | errori locali che si sovrappongono: il gradiente scende di uno strato |
| DFA | Direct Feedback Alignment (Nøkland, 2016) |
| Adafactor | Adafactor (Shazeer e Stern, 2018), senza primo momento |
| rango basso | fattorizzazione a rango basso, W = U·V |
| memoria a righe | product-key memory (Lample e altri, 2019) |
| sparsemax | sparsemax (Martins e Astudillo, 2016) |
| encoder a buchi, buchi lunghi | masked language modelling come in BERT; span masking come in SpanBERT |
| media dei pesi fra corpi | local SGD con media periodica dei pesi, come nel federated averaging |
| loop transformer | Transformer a pesi condivisi fra gli strati, come lo Universal Transformer |

## Il banco di prova

Transformer che prevede il token dopo: 4 blocchi da 128, 4 teste, contesto 64, 1.325.824 parametri, scritto in numpy. Testi italiani (tatoeba, ted2020, fairytaleqa), 4.096 token. Una correzione legge 16 finestre da 64 token. Stesso seme, stessi testi e stesso passo per tutti i modi: cambia solo ciò che si prova. Il modello di partenza sta in [transformer-numpy-cpu](https://github.com/MarinoGasparetti/transformer-numpy-cpu).

## In breve

| Domanda | Risposta |
|---|---|
| Chi vince a 10.000 correzioni? | Il classico: 5,738 bit. Poi D 5,824, A 5,883, C 6,122, B 6,215. |
| Si impara senza catena all'indietro fra i blocchi? | Sì, ma si perde: +0,145 bit con l'errore locale (A), +0,086 se ogni blocco impara anche dall'errore del blocco sopra (D). |
| E a 2.000 correzioni? | L'errore locale sembrava meglio del classico: 6,789 contro 6,868 bit (−0,079). |
| Il ritorno a caso (DFA) insegna? | No: 9,055 bit contro 6,868 (+2,187). |
| Quanto si risparmia sull'ottimizzatore? | Adafactor tiene 20.288 numeri, AdamW 2.653.184: 130 volte meno, per +0,083 bit a 2.000 correzioni. |
| Il rango basso conviene? | A 2.000 correzioni −40% di parametri e +18% di velocità per +0,208 bit. A 10.000, sopra l'errore locale, costa altri 0,33 bit ovunque e 0,24 solo nella rete. |
| Una memoria a righe al posto di una rete? | Stessi bit (5,724 contro 5,738), ma metà delle letture va a 148 righe su 65.536. |
| Sparsemax e uno schedario più grande la spargono? | No: metà delle letture in 45–50 righe su 4,2 milioni. |
| Si può vietare via codice la scorciatoia dei vicini? | No: il modello aggira il divieto. 7,588 bit contro 4,140. |
| E indurlo cambiando il compito? | Sì: con i buchi lunghi, senza i vicini fa 9,00 bit contro 15,04. |
| Quattro corpi con media dei pesi? | 18,4 milioni di esempi in 3,43 ore: buco di un token 4,115 bit, pezzo di 8 a 8,08. |
| Il loop transformer? | Misurato poco: a 4.000 correzioni è ancora a 9,634 bit, quasi la sola frequenza dei token. Sospeso. |

## I risultati, uno per uno

### 1. La prova breve premia l'errore locale

Con l'errore locale ogni blocco prevede il prossimo token dalla sua uscita (una norma sua e la tabella dei token, la stessa per tutti) e la pendenza non passa al blocco sotto. A 2.000 correzioni fa 6,789 bit contro 6,868 del classico. È più lento, 5.616 token al secondo contro 10.971: ogni blocco calcola la sua uscita su tutti i 4.096 token. I blocchi però non si aspettano, quindi quel lavoro si potrebbe dividere. Non provato.

### 2. La prova lunga lo boccia

Stessi modi portati a 10.000 correzioni, un corpo per modo. A è l'errore locale con Adafactor; B aggiunge il rango basso ovunque; C lo mette solo nella rete; D fa scendere la pendenza di ogni errore anche nel blocco sotto, e lì la ferma.

![I cinque modi a 10.000 correzioni](figure/prova-lunga.svg)

Il vantaggio dei primi passi era della partenza. Il distacco di A dal classico cresce: 0,11 a 4.000 correzioni, 0,13 a 8.000, 0,145 a 10.000.

![Il distacco dell'errore locale dal classico, da 2.000 a 10.000 correzioni](figure/sorpasso.svg)

D è il migliore dei nuovi: più i blocchi si parlano, più ci si avvicina al classico. Attenzione a un limite del confronto: a 2.000 correzioni l'errore locale girava con AdamW, a 10.000 con Adafactor, che da solo a 2.000 costava già 0,083 bit. Quanto del distacco finale sia dell'uno e quanto dell'altro non è misurato.

### 3. Adafactor: l'ottimizzatore quasi sparisce

AdamW tiene due numeri in più per ogni peso. Adafactor tiene, per ogni matrice, una riga e una colonna.

![Numeri tenuti in memoria da AdamW e da Adafactor](figure/ottimizzatore.svg)

A 2.000 correzioni costa 0,083 bit e va quasi alla stessa velocità (10.162 token al secondo contro 10.971). Da solo, a 10.000 correzioni, non è stato misurato.

### 4. Il rango basso si paga in bit

Con tutte le matrici dei blocchi scritte come U·V a rango 32 i parametri scendono da 1.325.824 a 801.536 e la velocità sale del 18%, per +0,208 bit a 2.000 correzioni. A lungo andare il conto sale: B perde 0,33 bit su A. Solo nella rete (C, 965.376 parametri) ne perde 0,24.

### 5. Il ritorno a caso non insegna

Con il Direct Feedback Alignment ogni blocco sotto riceve l'errore dell'uscita moltiplicato per una matrice fissa e a caso. Il blocco in cima impara, gli altri no: 9,055 bit, e 9,502 con Adafactor e rango basso insieme. La variante con le matrici calibrate (GrAPE) non è stata provata.

### 6. La memoria a righe: buona nei bit, concentrata nell'uso

Nel penultimo blocco la rete diventa una memoria: 65.536 righe, ogni token ne legge 8. Doveva servire a correggere il modello ritoccando poche righe. Nei bit tiene (5,724 contro 5,738 a 10.000 correzioni), ma le letture finiscono in poche righe tuttofare: ritoccarne una toccherebbe metà di ciò che il modello scrive.

![Righe lette e dove va metà delle letture](figure/righe-lette.svg)

Con una norma sulla domanda, sparsemax al posto di «le 8 migliori» e 4,2 milioni di righe i bit restano uguali (5,73) e la concentrazione peggiora. Sparsemax fa il suo lavoro, sceglie da sé circa 2 righe a token e fino a 21, ma niente spinge il modello verso le righe mai usate. La correzione mirata non è stata costruita.

### 7. Vietare la scorciatoia via codice: aggirato

Da qui il compito è riempire un buco leggendo 16 token per lato. Sei modi di leggere i token attorno arrivano fra 4,140 e 8,186 bit (tabella in [risultati.md](risultati.md)), e quasi tutto viene dai due vicini: nasconderli costa da 6 a 8 bit, i token a distanza 2 meno di 0,7.

Primo rimedio: a ogni correzione nascondere i posti che il modello guarda di più. Il modello ha messo l'84% dello sguardo sul vicino, che così gli viene sempre tolto, e ha lavorato con il resto: un'esca. Risultato 7,588 bit contro 4,140 senza divieto. Il divieto seguiva ciò che il modello dichiara di guardare, e quello lo controlla lui.

### 8. Indurre con i buchi lunghi: funziona

Secondo rimedio: cambiare il compito. Si nasconde un pezzo lungo da 1 a 16 token, in un punto a caso. Dentro il pezzo i vicini non ci sono, e a scegliere è il caso. L'encoder ha due giri di attenzione in tutte e due le direzioni.

![Bit senza i vicini e sul pezzo di 8, con e senza buchi lunghi](figure/buchi-lunghi.svg)

Addestrato sul buco di un solo token, senza i vicini il modello fa peggio della sola frequenza dei token, e quando scrive ripete («unun di una nuova nuova»). Addestrato sui buchi lunghi usa il testo lontano. Il prezzo: a pari esempi sa meno sul buco di un token (7,092 contro 4,742 bit).

### 9. Quattro corpi, media dei pesi

Ognuno dei quattro corpi ha un quarto del testo e il suo ottimizzatore; ogni 250 correzioni tutti prendono la media dei pesi di tutti. In 3,43 ore, con 18,4 milioni di esempi, il buco di un token scende a 4,115 bit e restano il pezzo di 8 a 8,08 e il «senza vicini» a 8,42. A 1,8 milioni di esempi i quattro corpi erano dove stava un corpo solo a 1,3 (7,03 contro 7,09): la media non sembra sprecare esempi. Il modello scrive pezzi di forma corretta e legati alla frase, «Sembra che [Tom sia molto felice.]»; il senso a volte è sbagliato.

### 10. Il loop transformer: misurato poco

Un solo blocco ripetuto a giri, con la domanda che rientra a ogni giro. È stato misurato per 4.000 correzioni: 9,634 bit sul buco di un token, quando la sola frequenza ne dà circa 9,9. Fare 1 giro o 64 dà lo stesso risultato (9,71, 9,63, 9,61). La regola «fermati quando il cambio fra i giri non si restringe più» non scatta mai. Sospeso lì: non dice se la strada sia buona o no.

## Cosa non ha funzionato

| Strada | Numero | Cosa insegna |
|---|---|---|
| Direct Feedback Alignment | 9,055 bit contro 6,868; 9,502 con gli altri cambi | Sul Transformer il ritorno a caso non basta; per togliere la catena servono obiettivi locali |
| Errore locale, a lungo | da −0,079 a 2.000 correzioni a +0,145 a 10.000 | Non giudicare dai primi passi |
| Rango basso ovunque (B) | 6,215 bit, +0,33 su A | Costa di più con più letture |
| Rango basso solo nella rete (C) | 6,122 bit, +0,24 su A | Meno peggio, ma il risparmio si paga |
| Uscite locali su tutti i 4.096 token | metà velocità: 5.616 token al secondo contro 10.971 | È lavoro uguale e separato per blocco: va diviso |
| Memoria a righe, 8 lette a token | metà delle letture in 148 righe su 65.536; lette il 38,4% | Così non si corregge in modo mirato |
| Norma, sparsemax, 4,2 milioni di righe | stessi bit (5,73); metà delle letture in 45–50 righe; 98,4% mai lette | Allargare non sparge: serve una spinta verso le righe non usate |
| Ricerca delle chiavi sulla grafica, programma ingenuo | 1.391 secondi contro 151 del processore | Non giudicare la grafica da un programma ingenuo |
| Un codice discreto fra lettura e voto | 10,004 bit contro 9,706 senza codici; nato un codice solo | Provare prima l'encoder da solo, sul testo vero |
| Nascita dei codici per somiglianza | 2–7 codici, poi fermo | Ciò che l'encoder capisce è tutto simile |
| Nascita dei codici sul buco peggiore | 1.498 codici in 1.500 passi | Senza una media ne nasce uno a ogni passo |
| Lati separati senza pesatura | 8,186 bit; 0,2% sui token rari | Senza la distanza l'ordine si perde |
| Divieto di guardare i posti più guardati | 7,588 bit contro 4,140 | Non vietare via codice: cambiare il compito |
| Buco di un token solo | senza vicini 15,04 bit; pezzo di 8 a 15,82 | Numeri buoni sul suo compito, ma non sa scrivere |
| Confronto con finestre per correzione diverse (64 contro 256) | 1,3 milioni di esempi contro 5,1 | Confrontare a pari esempi visti |
| Loop con norme sul flusso | 8,24 bit fissi su un testo finto | Attenzione e rete annegano in un flusso di grandezza 1 |
| Loop, fermata sul cambio relativo | 256 giri ovunque | Lo stato cresce in linea retta: il cambio relativo si restringe sempre |
| Loop, esame con la memoria di tutti i giri | 7,2 GB occupati | All'esame non serve tenere i conti |

## Regole che ne escono

- **Provare sempre lungo.** 2.000 correzioni hanno dato il verdetto sbagliato sull'errore locale, 600 sul loop.
- **A pari esempi visti**, non a pari correzioni.
- **Più i blocchi si parlano, meglio va.** Fra niente catena (A) e catena intera (classico) c'è una scala, e D sta in mezzo.
- **Ciò che si toglie si paga in bit.** L'unico cambio a buon prezzo nella prova breve è Adafactor.
- **Indurre, non vietare.** Un meccanismo che legge i segnali del modello viene aggirato; un compito diverso no.
- **Contare dove vanno le letture**, non solo i bit: la memoria a righe aveva bit buoni e un uso sbagliato.

## Limiti

- Ogni numero è una corsa sola, con un seme solo, su un modello da 1,33 milioni di parametri.
- L'errore locale con AdamW e Adafactor da solo non sono stati misurati a 10.000 correzioni: il «sorpasso» confronta due allestimenti diversi.
- C e D hanno girato su un processore diverso (i7-6700T): i loro tempi non si confrontano con gli altri.
- Sui quattro corpi manca la corsa di un corpo solo con gli stessi 18,4 milioni di esempi. «Non spreca esempi» poggia su un punto solo.
- La scrittura è stata giudicata a occhio, su poche frasi.
- Loop transformer: 4.000 correzioni, poi sospeso.
- Non fatti: GrAPE (DFA con matrici calibrate), sparsità strutturata (RigL), Forward-Forward, la correzione mirata delle righe.
- I rimedi per la memoria concentrata e per il divieto aggirato sono solo elencati in [risultati.md](risultati.md).
- Gli articoli citati qui non sono stati riletti per questo lavoro: i nomi servono a dire di che tecnica si tratta.

## Cosa c'è qui

| File | Contenuto |
|---|---|
| [risultati.md](risultati.md) | tutte le tabelle, prova per prova |
| `1_paradigm/` | il Transformer piccolo e i quattro cambi. `paradigm.py` lancia i modi, `model.py` ha i modi di imparare, `optimizer.py` AdamW e Adafactor, `layers.py` il rango basso |
| `2_autocorrection_0.1/` | memoria a righe: `memory.py`, 65.536 righe, 8 lette a token |
| `3_autocorrection_0.2/` | norma, sparsemax, 4,2 milioni di righe; `card.py` è la grafica usata per calcolare |
| `4_levels_0.1/` | `encoder_0.1.py`: il codice discreto. `encoder_0.2.py`: i sei modi di leggere i token attorno |
| `5_encoder_0.2/` | il divieto: `hiding.py` nasconde i posti più guardati |
| `6_encoder_0.3/` | buchi lunghi e due giri di attenzione. `together.py` e `post.py`: più corpi con media dei pesi. `look.py`: prova di scrittura |
| `7_loop_transformer_0.1/` | un blocco ripetuto a giri: `loop.py`, `turn.py` |
| `figure/genera.py` | rifà le figure dai numeri |

Le cartelle 2 e 3 usano i file di `1_paradigm` che non cambiano (attenzione, strati, errore, ottimizzatore, squadra di fili, testi). La 7 usa quelli di `6_encoder_0.3`. Per questo vanno tenute una accanto all'altra.

## Come rifare le prove

Servono Python 3 con numpy e i token dei testi: un file `output/tokens.npz` con due vettori, `seen` (testo visto) e `unseen` (mai visto), nella cartella della prova. Lo prepara `transformer/prepare.py` di [transformer-numpy-cpu](https://github.com/MarinoGasparetti/transformer-numpy-cpu). Qui non ci sono testi, token né pesi.

```
python3 -B 1_paradigm/check.py
python3 -B 1_paradigm/paradigm.py 10000 classico A B C D
python3 -B 2_autocorrection_0.1/autocorrection.py 10000 classico righe
python3 -B 3_autocorrection_0.2/autocorrection.py 10000 processore
python3 -B 4_levels_0.1/encoder_0.2.py 20000 A B C D E F
python3 -B 5_encoder_0.2/train.py 20000 libero blocco
python3 -B 6_encoder_0.3/train.py 20000 uno pezzi
python3 -B 7_loop_transformer_0.1/train.py 4000
```

Ogni `check.py` confronta le pendenze calcolate con quelle vere su un modello minuscolo, in pochi secondi e senza testi (nella cartella 4: `encoder_0.2.py controllo`). Le prove di scrittura con `look.py` vogliono anche `output/tokenizer.json` e il modello salvato dalla corsa. Su più corpi, lo stesso comando su ognuno, con il proprio numero e gli indirizzi di tutti:

```
python3 -B 6_encoder_0.3/together.py NUMERO CORREZIONI INDIRIZZO_0 INDIRIZZO_1 … pezzi
```

Il modo `scheda` della cartella 3 vuole Linux con `libEGL` e `libGLESv2` (OpenGL ES 3.1). Tutto parte dallo stesso seme: la stessa corsa ridà gli stessi numeri.
