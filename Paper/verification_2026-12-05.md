# Vérification de l'article « Minimax estimation of the diffusion coefficient… » (5 décembre 2026)

Objet : relecture ligne à ligne de `main.tex` (énoncés, preuves, dépendances logiques), puis passage à la classe `article` standard.

## 1. Résultat

- Aucune erreur mathématique trouvée dans les énoncés ni dans les preuves (sections 2 à 5 et annexes A à E).
- Aucun argument circulaire : le graphe des dépendances ci-dessous est acyclique.
- Cinq retouches mineures appliquées (section 3). Aucune ne change un énoncé.

Statut des affirmations. Les calculs internes à l'article ont été refaits (statut `proved`). Les théorèmes extérieurs sont utilisés avec leurs hypothèses vérifiées dans le texte, mais leur numérotation n'a pas été recontrôlée dans les sources elles-mêmes (statut `cited`) : Aronson 1968 (théorèmes 7 et C, propriétés (F.2)–(F.5)), Jia 2006 (théorèmes 3.1, 3.2, 4.1, éq. (3), p. 133), De Ryck–Lanthaler–Mishra 2021 (théorème 5.1, lemmes 3.1 et 3.8), Lieberman 1996 (théorème 4.9), Hörmander 1967 (théorème 1.1), Stroock–Varadhan 1979 (théorème 7.2.1), Karatzas–Shreve 1991 (théorème 3.5.1, corollaire 3.5.13), Freedman 1975 (théorème 1.6), Tsybakov 2009 (lemme 2.9), Aliprantis–Border 2006 (théorème 18.19), Revuz–Yor 1999 (IV.4.1), Vybíral 2006 (définition 2.1, théorème 2.12), Yarotsky 2017 (théorème 2).

## 2. Ordre logique (absence de circularité)

1. Outils : `lem:aronson` (Aronson) → `lem:design` ; `lem:moments` ; `lem:inverse`, `prop:decoder` → `lem:chart` ; `lem:structure`, `lem:prewavelets` (Jia) → `lem:regularity`, `lem:nonempty`, `prop:examples`, `prop:directional` ; `lem:ito-taylor` ; `lem:excess` ; `lem:existence`.
2. Borne supérieure : `lem:decomposition` → `lem:interlacing` ; `lem:bernstein` (autonome) ; `lem:covering` ; ces quatre résultats → `thm:oracle-emp`. `lem:occupation`, `lem:no-spike`, `cor:occupation` → `lem:ratio`. `thm:oracle-emp` + `lem:ratio` + `lem:excess` → `thm:population`. `lem:truncated-power` → `thm:realization` ; `lem:chart-network` ; ces résultats + `lem:regularity` → `thm:approximation`. `lem:remainders`.
3. Borne inférieure : `lem:gauss`, `lem:derivatives`, `lem:compare`, `lem:duhamel`, `lem:bridge` → `prop:chi-square` → `lem:kl` ; `lem:hypotheses`, `lem:gv` ; → `thm:lower`. `lem:hitting`, `lem:coupling` → `thm:floor`.
4. Théorème principal : `thm:population` + `thm:approximation` + `lem:remainders` (borne supérieure) et `thm:lower` (borne inférieure) → `thm:minimax`, puis corollaires.
5. Compléments, tous en aval : `prop:gap` et `prop:unconstrained-gap` (réutilisent l'étape 2 de la preuve de `thm:oracle-emp`), `cor:no-super` (utilise `thm:minimax` et `thm:population`), `prop:subsampling` (utilise `cor:l2`), `prop:bumps`, `prop:linear`, `prop:dimension-one`, `lem:b-not-c`.

Aucun résultat n'est invoqué dans la preuve d'un résultat dont il dépend.

## 3. Retouches appliquées dans `main.tex`

1. Preuve de `lem:hitting`, étape 2 : `\mathbf P'` remplacé par `\bar{\mathbf P}` (coquille, la probabilité `\mathbf P'` n'était pas définie).
2. Preuve de `thm:floor`, étape 4 : « $\mathsf L+\mathsf L'\ge\gamma$ for a number $\mathfrak m\ge0$ » corrigé en « $\mathsf L+\mathsf L'\ge\mathfrak m$ ».
3. Preuve de `lem:occupation` : suppression du `\sup_{x}` dans la définition de $\mathsf T$ (la somme ne dépend pas de $x$).
4. Preuve de `thm:oracle-emp`, étape 2 : ajout de la convention $\mathcal B\ge1$, donc $\mathcal B\ge\varepsilon$ et $k_\varepsilon\ge1$ (l'indice $k$ parcourt alors un ensemble non vide et le terme $\log(2+\log_2(\mathcal B/\varepsilon))$ est bien défini).
5. Preuve de `lem:ratio`, étape 1 : phrase ajoutée pour dire que `lem:bernstein`, énoncé pour la filtration $(\mathcal G_n)$, vaut pour toute suite finie de différences de martingale, donc pour $N$ variables indépendantes centrées.

Deux reformulations de mise en page (aucun changement de sens) : « for the inference » dans l'introduction, et l'inégalité de Jensen de la preuve de `prop:chi-square` placée en équation hors texte.

## 4. Passage à la classe `article`

- `main.tex` : `\documentclass[11pt,a4paper]{article}` avec `babel`, `geometry`, `amsmath`, `amssymb`, `amsthm`, `enumitem`, `array`, `booktabs`, `cite`, `hyperref`. Aucun fichier de style de revue.
- Page de titre selon Krantz (*Mathematical Publishing*, section 5.2) : titre, auteurs, affiliations, adresses postales et électroniques, date, résumé, classification MSC 2020 et mots-clés en notes de première page, remerciement à l'ANR en note du titre.
- Bibliographie : style `amsplain` ; les numéros d'article (« Paper No. … ») passent du champ `eid` au champ `pages` pour rester imprimés.
- Compilation : `latexmk -pdf main.tex`, 84 pages, aucune référence indéfinie, aucun `Overfull \hbox`, aucun avertissement BibTeX.

## 5. Fichiers

- `main.tex`, `references.bib`, `out/main.pdf` : version `article` standard.
- `main_ems.tex`, `references_ems.bib`, `out/main_ems.pdf` : version EMS figée (copie de l'état du 27 novembre 2026).
- `main.tex.bak-2026-12-05-ems`, `references.bib.bak-2026-12-05` : sauvegardes brutes.
