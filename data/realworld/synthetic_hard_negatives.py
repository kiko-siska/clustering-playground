"""Deliberately adversarial synthetic hard-negative pairs (2026-07-20).

These are NOT real collected articles -- they are hand-written by the agent
building this dataset, explicitly to stress-test the exact failure mode
already documented in algorithms/my_clustering.py's docstring: shared
BOILERPLATE PHRASING across genuinely unrelated events. Each pair shares
near-identical surface phrasing / sentence structure (the kind of thing a
bag-of-lemmas Jaccard or even a shingle/embedding signal could latch onto)
while describing two different real-world events, different people, places,
or numbers -- i.e. two articles that MUST be judged as different stories.

Four categories, ~6 pairs each (per the task's 20-30 target):
  - casualty_count: shared "X obetí"-style casualty phrasing, different
    unrelated tragedies (different location/cause/date).
  - sports_recap: shared scoreline/recap phrasing, different unrelated
    matches (different clubs/competition/date).
  - political_statement: shared promise/statement phrasing, different
    unrelated politicians/countries/events.
  - economic_indicator: shared generic indicator phrasing, different
    countries/periods.

Each pair is written as (pair_key, category, article_a, article_b), where
each article is (language, title, body). `hours_apart` records how many
hours apart the two are given synthetic ingested_ts values in
build_dataset.py -- deliberately kept UNDER 72h (production's active-cluster
candidacy window; algorithms/production/cascade.py's
DEFAULT_ACTIVE_WINDOW_HOURS) so every pair actually gets evaluated as a
merge candidate by the cascade/my_clustering rather than being silently
excluded by the window filter, but spread across a range (~20-70h, crossing
both the 24h and 48h marks) so a require_same_day_hours gate at 24 or 48
(the same option set tune_gray_zone.py already sweeps) has a real, honest
mix of pairs it would and wouldn't catch -- not all clustered at one
convenient value.
"""
from __future__ import annotations

HARD_NEGATIVES: list[dict] = [
    # --- casualty_count -------------------------------------------------
    {
        "pair_key": "casualty_bus_vs_factory",
        "category": "casualty_count",
        "hours_apart": 22,
        "a": ("sk", "Nehoda autobusu na východnom Slovensku si vyžiadala päť obetí",
              "Autobus zišiel z cesty pri Michalovciach, na mieste zasahovali záchranári. Nehoda si vyžiadala päť obetí, ďalší cestujúci utrpeli zranenia."),
        "b": ("sk", "Výbuch v poľskej továrni si vyžiadal päť obetí",
              "V chemickej továrni pri Katoviciach došlo k výbuchu. Podľa poľských záchranárov si nešťastie vyžiadalo päť obetí a niekoľko zranených."),
    },
    {
        "pair_key": "casualty_flood_vs_landslide",
        "category": "casualty_count",
        "hours_apart": 30,
        "a": ("sk", "Záplavy na juhu Francúzska si vyžiadali osem obetí",
              "Prudké dažde spôsobili záplavy v regióne Provence. Podľa miestnych úradov si živel vyžiadal osem obetí a desiatky ľudí museli evakuovať."),
        "b": ("sk", "Zosuv pôdy v Indonézii si vyžiadal osem obetí",
              "Po intenzívnych dažďoch došlo na ostrove Jáva k zosuvu pôdy. Katastrofa si vyžiadala osem obetí, záchranári stále pátrajú po nezvestných."),
    },
    {
        "pair_key": "casualty_apartment_fire_vs_hotel_fire",
        "category": "casualty_count",
        "hours_apart": 46,
        "a": ("sk", "Požiar bytovky v Košiciach si vyžiadal tri obete",
              "V panelovom dome na sídlisku Ťahanovce vypukol v noci požiar. Hasiči evakuovali desiatky obyvateľov, požiar si napokon vyžiadal tri obete."),
        "b": ("sk", "Požiar hotela v Turecku si vyžiadal tri obete",
              "V turistickom stredisku pri Antalyi vypukol požiar v hoteli. Podľa tureckých médií si nešťastie vyžiadalo tri obete, viacero hostí utrpelo popáleniny."),
    },
    {
        "pair_key": "casualty_train_collision_two_cities",
        "category": "casualty_count",
        "hours_apart": 58,
        "a": ("sk", "Zrážka vlakov pri Žiline si vyžiadala dve obete",
              "Na trati medzi Žilinou a Vrútkami sa zrazili dva osobné vlaky. Nehoda si vyžiadala dve obete a desiatky zranených cestujúcich."),
        "b": ("cs", "Srážka vlaků u Olomouce si vyžádala dvě oběti",
              "Na trati u Olomouce došlo k čelní srážce dvou vlaků. Nehoda si podle záchranářů vyžádala dvě oběti a řadu zraněných."),
    },
    {
        "pair_key": "casualty_avalanche_vs_rockslide",
        "category": "casualty_count",
        "hours_apart": 66,
        "a": ("sk", "Lavína vo Vysokých Tatrách si vyžiadala jednu obeť",
              "Horská záchranná služba potvrdila, že lavína zasypala skupinu turistov. Nešťastie si vyžiadalo jednu obeť, ďalší dvaja boli zranení."),
        "b": ("sk", "Zosuv skál v rakúskych Alpách si vyžiadal jednu obeť",
              "V oblasti Tirolska sa uvoľnili skaly na turistický chodník. Podľa rakúskej polície si nehoda vyžiadala jednu obeť."),
    },
    {
        "pair_key": "casualty_ferry_two_countries",
        "category": "casualty_count",
        "hours_apart": 40,
        "a": ("sk", "Potopenie trajektu pri Filipínach si vyžiadalo dvanásť obetí",
              "Trajekt sa potopil počas búrky neďaleko ostrova Cebu. Filipínske úrady potvrdili dvanásť obetí, desiatky ľudí sa naďalej pohrešujú."),
        "b": ("sk", "Potopenie lode pri Bangladéši si vyžiadalo dvanásť obetí",
              "Preplnená loď sa prevrátila na rieke Padma. Podľa bangladéšskych záchranárov si nešťastie vyžiadalo dvanásť obetí."),
    },
    # --- sports_recap -----------------------------------------------------
    {
        "pair_key": "sports_slovan_vs_trnava",
        "category": "sports_recap",
        "hours_apart": 28,
        "a": ("sk", "Slovan zvíťazil 2:1 v dramatickom závere zápasu",
              "Futbalisti Slovana zdolali v poslednom kole súpera 2:1, rozhodujúci gól padol v nadstavenom čase. Fanúšikovia oslavovali víťazstvo do neskorých hodín."),
        "b": ("sk", "Trnava zvíťazila 2:1 v dramatickom závere zápasu",
              "Trnavčania zdolali v domácom prostredí súpera 2:1, o víťazstve rozhodol gól v nadstavenom čase. Diváci na štadióne oslavovali dlho po zápase."),
    },
    {
        "pair_key": "sports_hokej_kosice_vs_zvolen",
        "category": "sports_recap",
        "hours_apart": 52,
        "a": ("sk", "Košice zdolali súpera 3:2 po samostatných nájazdoch",
              "Hokejisti Košíc zvíťazili nad súperom 3:2 po samostatných nájazdoch. Rozhodujúci nájazd premenil kapitán tímu."),
        "b": ("sk", "Zvolen zdolal súpera 3:2 po samostatných nájazdoch",
              "Zvolenskí hokejisti si pripísali víťazstvo 3:2 po samostatných nájazdoch. Rozhodujúci nájazd premenil útočník tímu."),
    },
    {
        "pair_key": "sports_tennis_finals_different_tournaments",
        "category": "sports_recap",
        "hours_apart": 64,
        "a": ("en", "Local favorite wins in straight sets to claim the title",
              "The home crowd erupted as the top seed closed out the final in straight sets, 6-3, 6-4, to claim her first title of the season."),
        "b": ("en", "Local favorite wins in straight sets to claim the title",
              "A raucous crowd cheered as the second seed closed out the final in straight sets, 6-4, 6-2, to claim his maiden title on tour."),
    },
    {
        "pair_key": "sports_basketball_comeback_two_leagues",
        "category": "sports_recap",
        "hours_apart": 36,
        "a": ("sk", "Neuveriteľný obrat priniesol víťazstvo v poslednej minúte",
              "Basketbalisti prehrávali o 15 bodov, no v poslednej minúte strelili rozhodujúce body a zápas napokon vyhrali."),
        "b": ("sk", "Neuveriteľný obrat priniesol víťazstvo v poslednej minúte",
              "Hádzanári prehrávali o 15 gólov, no v záverečnej minúte dokázali skóre otočiť a zápas napokon vyhrali."),
    },
    {
        "pair_key": "sports_football_relegation_two_clubs",
        "category": "sports_recap",
        "hours_apart": 20,
        "a": ("sk", "Klub zostúpil do nižšej súťaže po neúspešnej sezóne",
              "Po sérii prehier klub definitívne potvrdil zostup do druhej ligy. Vedenie sľúbilo okamžitý návrat medzi elitu."),
        "b": ("sk", "Klub zostúpil do nižšej súťaže po neúspešnej sezóne",
              "Po slabých výsledkoch v jarnej časti klub oficiálne zostúpil o súťaž nižšie. Fanúšikovia žiadajú zmeny vo vedení."),
    },
    {
        "pair_key": "sports_marathon_record_two_cities",
        "category": "sports_recap",
        "hours_apart": 70,
        "a": ("en", "Runner smashes course record in dominant victory",
              "The Kenyan runner crossed the finish line more than two minutes ahead of the field, smashing the course record set a decade ago."),
        "b": ("en", "Runner smashes course record in dominant victory",
              "The Ethiopian runner crossed the finish line more than two minutes ahead of the field, smashing the course record set eight years ago."),
    },
    # --- political_statement -----------------------------------------------
    {
        "pair_key": "political_corruption_pledge_two_ministers",
        "category": "political_statement",
        "hours_apart": 44,
        "a": ("sk", "Minister sľúbil rezolútny boj proti korupcii",
              "Novovymenovaný minister vnútra na tlačovej konferencii sľúbil rezolútny boj proti korupcii a avizoval personálne zmeny v rezorte."),
        "b": ("sk", "Minister sľúbil rezolútny boj proti korupcii",
              "Novovymenovaný minister spravodlivosti pri nástupe do funkcie sľúbil rezolútny boj proti korupcii a ohlásil audit rezortu."),
    },
    {
        "pair_key": "political_unity_speech_two_countries",
        "category": "political_statement",
        "hours_apart": 60,
        "a": ("en", "Prime minister calls for national unity in televised address",
              "In a televised address, the prime minister called for national unity, urging citizens to look past political divisions during the crisis."),
        "b": ("en", "Prime minister calls for national unity in televised address",
              "In a televised address, the prime minister called for national unity, urging citizens to set aside partisan differences amid the economic downturn."),
    },
    {
        "pair_key": "political_resign_pressure_two_officials",
        "category": "political_statement",
        "hours_apart": 26,
        "a": ("sk", "Opozícia žiada demisiu ministra po škandále",
              "Opozičné strany na mimoriadnej tlačovke požadovali okamžitú demisiu ministra hospodárstva po zverejnení podozrivých zákaziek."),
        "b": ("sk", "Opozícia žiada demisiu ministra po škandále",
              "Opozičné hnutia žiadali demisiu ministra dopravy po tom, čo médiá zverejnili podozrivé verejné obstarávanie v rezorte."),
        },
    {
        "pair_key": "political_sanctions_statement_two_regions",
        "category": "political_statement",
        "hours_apart": 54,
        "a": ("en", "Foreign ministry vows firm response to new sanctions",
              "The foreign ministry issued a statement vowing a firm and proportionate response to the newly announced sanctions package."),
        "b": ("en", "Foreign ministry vows firm response to new sanctions",
              "The foreign ministry released a statement promising a firm and proportionate response to the latest round of sanctions."),
    },
    {
        "pair_key": "political_coalition_talks_two_countries",
        "category": "political_statement",
        "hours_apart": 33,
        "a": ("sk", "Rokovania o novej koalícii pokračujú, dohoda je blízko",
              "Lídri strán potvrdili, že rokovania o zložení novej vládnej koalície pokračujú a dohoda by mohla byť oznámená v najbližších dňoch."),
        "b": ("sk", "Rokovania o novej koalícii pokračujú, dohoda je blízko",
              "Predstavitelia strán uviedli, že rokovania o novej koaličnej vláde pokračujú a finálna dohoda sa očakáva v priebehu týždňa."),
    },
    {
        "pair_key": "political_referendum_call_two_topics",
        "category": "political_statement",
        "hours_apart": 48,
        "a": ("sk", "Prezident vyzval na referendum o kľúčovej otázke",
              "Prezident vo svojom prejave vyzval na vypísanie referenda o vstupe krajiny do obranného paktu."),
        "b": ("sk", "Prezident vyzval na referendum o kľúčovej otázke",
              "Prezident v prejave k národu vyzval na vypísanie referenda o reforme dôchodkového systému."),
    },
    # --- economic_indicator -------------------------------------------------
    {
        "pair_key": "economic_inflation_two_countries",
        "category": "economic_indicator",
        "hours_apart": 62,
        "a": ("sk", "Inflácia klesla na 3,2 percenta, najnižšiu hodnotu za posledný rok",
              "Štatistický úrad zverejnil údaje, podľa ktorých medziročná inflácia klesla na 3,2 percenta, čo je najnižšia hodnota za posledný rok."),
        "b": ("sk", "Inflácia klesla na 3,2 percenta, najnižšiu hodnotu za posledný rok",
              "Podľa poľského štatistického úradu medziročná inflácia klesla na 3,2 percenta, najnižšiu úroveň za posledných dvanásť mesiacov."),
    },
    {
        "pair_key": "economic_unemployment_two_periods",
        "category": "economic_indicator",
        "hours_apart": 38,
        "a": ("en", "Unemployment rate falls to 4.1%, lowest in two years",
              "The labor ministry reported the unemployment rate fell to 4.1% last month, the lowest level recorded in the past two years."),
        "b": ("en", "Unemployment rate falls to 4.1%, lowest in two years",
              "The national statistics office reported unemployment fell to 4.1% this quarter, the lowest figure in two years."),
    },
    {
        "pair_key": "economic_gdp_growth_two_countries",
        "category": "economic_indicator",
        "hours_apart": 24,
        "a": ("sk", "HDP vzrástol o 2,4 percenta, ekonomika prekonala očakávania",
              "Podľa predbežných údajov HDP krajiny medziročne vzrástol o 2,4 percenta, čím prekonal odhady analytikov."),
        "b": ("sk", "HDP vzrástol o 2,4 percenta, ekonomika prekonala očakávania",
              "Podľa štatistického úradu susednej krajiny HDP medziročne vzrástol o 2,4 percenta, čo prekonalo prognózy trhu."),
    },
    {
        "pair_key": "economic_central_bank_rate_two_banks",
        "category": "economic_indicator",
        "hours_apart": 56,
        "a": ("en", "Central bank holds interest rates steady amid inflation concerns",
              "The central bank kept its benchmark interest rate unchanged, citing persistent inflation concerns and global uncertainty."),
        "b": ("en", "Central bank holds interest rates steady amid inflation concerns",
              "The regional central bank left its policy rate unchanged, pointing to continued inflation pressures and external risks."),
    },
    {
        "pair_key": "economic_trade_deficit_two_countries",
        "category": "economic_indicator",
        "hours_apart": 68,
        "a": ("sk", "Obchodný deficit sa prehĺbil na rekordnú úroveň",
              "Colná správa zverejnila údaje, podľa ktorých sa obchodný deficit krajiny prehĺbil na rekordnú úroveň za posledné desaťročie."),
        "b": ("sk", "Obchodný deficit sa prehĺbil na rekordnú úroveň",
              "Podľa colných štatistík susednej krajiny sa jej obchodný deficit prehĺbil na rekordnú úroveň za posledných desať rokov."),
    },
    {
        "pair_key": "economic_retail_sales_two_periods",
        "category": "economic_indicator",
        "hours_apart": 42,
        "a": ("en", "Retail sales rise 0.8% as consumer spending rebounds",
              "Retail sales climbed 0.8% last month as consumer spending rebounded following a weak start to the year."),
        "b": ("en", "Retail sales rise 0.8% as consumer spending rebounds",
              "Retail sales increased 0.8% in the latest reading as consumer spending rebounded after a sluggish previous quarter."),
    },
]
