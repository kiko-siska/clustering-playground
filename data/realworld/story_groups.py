"""Manually-verified real cross-source duplicate groups, built 2026-07-20 by
reading data/realworld/raw_feeds.json (453 items across sita, aktuality.sk,
sme.sk, teraz.sk/TASR, ceskenoviny.cz/CTK, and Reuters/AP/pravda.sk mirrored
via Google News site: queries -- see fetch_feeds.py's docstring for why the
mirror approach was used for the three outlets with no scrapeable direct
feed).

Each group is one real-world event/story, confirmed by actually reading the
title (and where ambiguous, the summary) of every member -- not just topic
overlap. Ambiguous candidates (same broad topic, different specific fact,
e.g. two different Boeing stories, two different Ukraine-drone-strike
casualty reports on different targets) were DELIBERATELY EXCLUDED rather than
guessed at, per the task's instruction to skip rather than mislabel.

Each entry: (group_label, [(source, exact_title), ...]).  `source` values
match fetch_feeds.py's FEEDS source column (teraz.sk_tasr, ctk_ceskenoviny,
reuters_via_googlenews, ap_via_googlenews, pravda.sk_via_googlenews are the
real outlet, just fetched via a mirror -- see that file's comments).
"""
from __future__ import annotations

GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "kevin_keegan_dies",
        [
            ("sme.sk", "Vo veku 75 rokov zomrel legendárny hráč Liverpoolu a dvojnásobný držiteľ Zlatej lopty Kevin Keegan"),
            ("ctk_ceskenoviny", "Legenda anglického fotbalu Kevin Keegan podlehl rakovině"),
            ("reuters_via_googlenews", "Former England captain and manager Kevin Keegan dies at 75"),
        ],
    ),
    (
        "burnham_inaugural_plan",
        [
            ("sita", "Nový premiér sľúbil 10-ročný plán na oživenie Británie, boj proti bezdomovectvu aj neochvejnú podporu Ukrajiny"),
            ("ctk_ceskenoviny", "Nový britský premiér Burnham slíbil nový politický a ekonomický model"),
            ("reuters_via_googlenews", "Britain's new prime minister Andy Burnham vows to end years of instability"),
        ],
    ),
    (
        "trump_calls_burnham_manchester",
        [
            ("aktuality.sk", "Trump volal novému britskému premiérovi Burnhamovi. Prvý telefonát priniesol aj pozvanie do Manchestru"),
            ("teraz.sk_tasr", "Britský premiér telefonoval s Trumpom, vraj ho pozval do Manchestru"),
            ("pravda.sk_via_googlenews", "Ešte nedávno Trumpa ostro kritizoval, teraz ho pozýva do Manchestru. Burnham s prezidentom USA prelomil ľady"),
        ],
    ),
    (
        "burnham_seventh_pm",
        [
            ("sme.sk", "Do čela Veľkej Británie nastupuje siedmy premiér za desať rokov. Kto je Kráľ severu?"),
            ("ap_via_googlenews", "Andy Burnham becomes the UK’s seventh prime minister in a decade after Starmer resigns"),
        ],
    ),
    (
        "el_mayo_life_sentence",
        [
            ("aktuality.sk", "El Mayo dostal doživotie bez šance na prepustenie. Newyorský súd potrestal vodcu kartelu Sinaloa za masívny obchod s drogami"),
            ("reuters_via_googlenews", "Mexican drug kingpin Ismael 'El Mayo' Zambada sentenced in US to life in prison"),
            ("ap_via_googlenews", "Ex-Mexican drug lord Ismael ‘El Mayo’ Zambada denounces violence as he's sentenced to life in prison"),
        ],
    ),
    (
        "world_cup_final_torres_goal",
        [
            ("reuters_via_googlenews", "Spain battle past 10-man Argentina 1-0 in extra time to win World Cup"),
            ("ap_via_googlenews", "Spain wins the World Cup by beating Argentina 1-0 on Ferran Torres’ goal in extra time"),
            ("ap_via_googlenews", "How Ferran Torres scored the World Cup-winning goal for Spain to beat Argentina"),
        ],
    ),
    (
        "world_cup_final_scuffle",
        [
            ("reuters_via_googlenews", "Tempers flare at end of Spain-Argentina World Cup final"),
            ("ap_via_googlenews", "Spain’s on-field World Cup celebrations marred by scuffles with Argentina players"),
            ("pravda.sk_via_googlenews", "Zákerná Argentína nepredviedla vôbec nič. Messi a spol. sa snažili zmeniť finále na pouličnú bitku"),
        ],
    ),
    (
        "world_cup_trophy_trump",
        [
            ("reuters_via_googlenews", "Boos as Trump and Infantino enter the field for World Cup trophy ceremony"),
            ("ap_via_googlenews", "Trump celebrates the World Cup as a US victory as he presents trophy to the winner, Spain"),
        ],
    ),
    (
        "iran_10day_ceasefire_proposal",
        [
            ("aktuality.sk", "Irán dostal návrh na desaťdňové prímerie. Sprostredkovatelia chcú znížiť napätie s USA po júlových útokoch"),
            ("reuters_via_googlenews", "Mediators propose 10-day ceasefire to revive Iran-U.S. interim deal, senior Iranian official tells Reuters"),
            ("pravda.sk_via_googlenews", "Teherán dostal návrh na prímerie, prezident však hovorí o „totálnej vojne“"),
        ],
    ),
    (
        "pentagon_concealed_wounded",
        [
            ("ctk_ceskenoviny", "Pentagon nezmínil desítky vojáků zraněných ve válce s Íránem, píše NYT"),
            ("pravda.sk_via_googlenews", "Pentagon mlčal o sérii útokov na Američanov. Vyšli najavo škody po iránskych úderoch"),
        ],
    ),
    (
        "houthis_saudi_blockade",
        [
            ("aktuality.sk", "Húsíovia vyhlasujú námorné embargo na Saudskú Arábiu. Odvetný krok po raketách a dronoch na letisko Abhá"),
            ("reuters_via_googlenews", "Yemen's Houthis declare naval blockade against Saudi Arabia"),
            ("ap_via_googlenews", "Yemen’s Iranian-backed Houthis say they will block Saudi shipping at Red Sea gateway"),
        ],
    ),
    (
        "lebanon_army_three_villages",
        [
            ("aktuality.sk", "Libanonská armáda preberá kontrolu nad troma dedinami. Začali sa prvé operácie na juhu krajiny"),
            ("teraz.sk_tasr", "Libanonská armáda preberá kontrolu nad troma dedinami na juhu krajiny"),
        ],
    ),
    (
        "cuba_espionage_us_government",
        [
            ("aktuality.sk", "USA hovoria o najväčšej špionážnej afére v dejinách. Kuba mala roky prenikať do vrcholov exekutívy USA"),
            ("teraz.sk_tasr", "USA tvrdia, že Kuba prenikla do najvyšších kruhov americkej vlády"),
        ],
    ),
    (
        "italy_attache_expelled_russia",
        [
            ("sita", "Ruská pomsta za odhalenie špiónov. Taliansky vojenský atašé v Moskve si musí baliť kufre"),
            ("teraz.sk_tasr", "Rusko vyhostilo talianskeho vojenského pridelenca"),
        ],
    ),
    (
        "belgorod_bus_attack_five_dead",
        [
            ("sita", "Útok na linkový autobus v ukrajinsko-ruskom pohraničí zabil podľa Moskvy päť osôb vrátane dieťaťa"),
            ("teraz.sk_tasr", "Rusko hlási päť obetí po útoku dronu na autobus v Belgorodskej oblasti"),
            ("ctk_ceskenoviny", "Nejméně pět životů a 23 zraněných si vyžádal útok na autobus v Rusku"),
        ],
    ),
    (
        "odesa_ship_attack_ten_dead",
        [
            ("ctk_ceskenoviny", "Ruský útok na nákladní loď u Oděsy zabil deset lidí, uvedl ukrajinský úřad"),
            ("reuters_via_googlenews", "Four Indians killed in attack on ship leaving Ukraine's Odesa, New Delhi says"),
            ("reuters_via_googlenews", "Russian attack on corn ship off Ukraine's Odesa kills 10"),
            ("pravda.sk_via_googlenews", "Rusi raketami zaútočili na tureckú loď. Počet obetí sa vyšplhal už na 10"),
        ],
    ),
    (
        "pavlohrad_kab_bomb_range",
        [
            ("sme.sk", "SME Online: Útok na ukrajinský Pavlohrad ukázal väčší dolet ruských navádzaných bômb"),
            ("teraz.sk_tasr", "Útok na Pavlohrad ukázal väčší dolet ruských navádzaných bômb KAB"),
            ("pravda.sk_via_googlenews", "Nová hrozba pre ukrajinské vnútrozemie: Modernizované bomby KAB doleteli až do Pavlohradu"),
        ],
    ),
    (
        "cz_constitutional_court_nato_pavel",
        [
            # NOTE: teraz.sk's category RSS feed only keeps ~15 items and
            # rotated this story out between the initial manual read-through
            # and the final frozen fetch (its "ÚS v ČR podľa vlády
            # prekročil právomoci..." item) -- dropped rather than
            # re-fetching again and risking further drift; still a
            # confident 3-way match on the remaining members.
            ("aktuality.sk", "Vláda obvinila Ústavný súd z prekročenia právomocí. Babišov kabinet žiada zamietnuť Pavlovu žalobu na NATO samit"),
            ("ctk_ceskenoviny", "Vláda žádá, aby ÚS zamítl Pavlovu žalobu a o věci nerozhodoval Šámal"),
            ("pravda.sk_via_googlenews", "„Jedna zahraničná politika, nie dve.“ Vláda ČR nesúhlasí s rozhodnutím ÚS o účasti Petra Pavla na summite NATO"),
        ],
    ),
    (
        "cz_school_mobile_ban",
        [
            ("aktuality.sk", "Česká vláda pritvrdí voči mobilom v školách. Plaga a Babiš presadili zákaz napriek ostrej kritike"),
            ("teraz.sk_tasr", "Česká vláda je za zákaz mobilov v školách, detský ombudsman je proti"),
            ("ctk_ceskenoviny", "Vláda podpořila zákaz používání mobilních telefonů ve školách"),
        ],
    ),
    (
        "aliexpress_eu_fine",
        [
            ("ctk_ceskenoviny", "Evropská komise vyměřila AliExpressu za nelegální výrobky pokutu 550 milionů eur"),
            ("reuters_via_googlenews", "AliExpress hit with $629 million EU fine over sales of illegal, counterfeit products"),
            ("ap_via_googlenews", "EU hits AliExpress with a record 550 million-euro fine over unsafe and counterfeit goods"),
        ],
    ),
    (
        "hamas_new_leader",
        [
            ("aktuality.sk", "Hamas má nového lídra po zabití Sinwára. Politické vedenie hnutia preberá Chalíl Hajja z Gazy"),
            ("ctk_ceskenoviny", "Hamás zvolil jako nového vůdce Chalíla Hajju, oznámilo hnutí"),
            ("reuters_via_googlenews", "Hamas names Khalil Al-Hayya as new overall leader"),
        ],
    ),
    (
        "bulgaria_us_tanker_base",
        [
            ("aktuality.sk", "Bulharsko rieši spor o americké tankery. Radev žiada parlament o presun lietadiel na základňu Bezmer"),
            ("reuters_via_googlenews", "Bulgaria to ask parliament to allow US tanker aircraft to be stationed at military base"),
        ],
    ),
    (
        "madrid_wildfire",
        [
            ("teraz.sk_tasr", "Požiar pri Madride zničil už 26.000 hektárov, evakuovali 1200 ľudí"),
            ("reuters_via_googlenews", "Spain's largest wildfire of the year burns for a fifth day as new heatwave looms"),
            ("pravda.sk_via_googlenews", "Španielsko v plameňoch: Ničivé požiare spálili desaťtisíce hektárov, hlásia aj obete"),
        ],
    ),
    (
        "spain_fountain_teen_death",
        [
            ("ctk_ceskenoviny", "Ve Španělsku při fotbalových oslavách zahynul 13letý chlapec"),
            ("reuters_via_googlenews", "Teenager dies in Spain after fountain collapses during World Cup celebrations"),
            ("pravda.sk_via_googlenews", "Oslavy sa zmenili na tragédiu. Futbalovú fiestu v Španielsku neprežil 13"),
        ],
    ),
    (
        "judit_polgar_hungary_president",
        [
            ("reuters_via_googlenews", "Hungary's PM Magyar to ask chess champion Judit Polgar to become president"),
            ("pravda.sk_via_googlenews", "Magyar vytiahol prekvapivé meno novej prezidentky. Maďarsko môže viesť legendárna Judit Polgárová"),
            ("sme.sk", "Dámsky gambit v Maďarsku. Magyar označil, koho chce za prezidentku, jeho kroky vyvolávajú kritiku"),
        ],
    ),
    (
        "dej_motorbike_accident",
        [
            ("sme.sk", "Poslanec PS Dej mal nehodu s motorkárom v Bratislave"),
            ("pravda.sk_via_googlenews", "Poslanec Dávid Dej mal nehodu s motorkárom v Bratislave"),
        ],
    ),
    (
        "ocistec_slobodnik_testimony",
        [
            ("sme.sk", "V Očistci zaznelo kľúčové svedectvo. Slobodník potvrdil existenciu zločineckej skupiny v polícii"),
            ("aktuality.sk", "Kauza Očistec: Výpoveď Bernarda Slobodníka pred súdom môže pomôcť Dušanovi Kováčikovi"),
            ("pravda.sk_via_googlenews", "Očistec pokračuje, na súd prišiel vypovedať kajúcnik Slobodník"),
        ],
    ),
    (
        "heart_medicine_recall",
        [
            ("teraz.sk_tasr", "ŠÚKL informuje o stiahnutí lieku na zlepšenie funkcie srdca z trhu"),
            ("pravda.sk_via_googlenews", "Srdciari pozor, z trhu sa sťahuje dôležitý liek. Dôvodom je problém s kvalitou. Z lekární zmizne aj jeden liek na rakovinu"),
        ],
    ),
    (
        "taylor_farms_cyclospora",
        [
            ("reuters_via_googlenews", "FDA says Taylor Farms cyclospora finding was a false positive"),
            ("ap_via_googlenews", "Taylor Farms recalls lettuce shipped to 27 states over cyclospora risk"),
        ],
    ),
    (
        "china_landslide_rescue",
        [
            ("reuters_via_googlenews", "Chinese rescuers use explosives to clear boulders trapping landslide victims"),
            ("ap_via_googlenews", "Rescuers in China search the rubble for survivors of landslide that killed 8 and left 34 missing"),
        ],
    ),
    (
        "putin_meets_nk_fm",
        [
            ("ctk_ceskenoviny", "Putin se setkal s ministryní KLDR a poděkoval za pomoc ve válce proti Ukrajině"),
            ("reuters_via_googlenews", "Russia's Putin meets North Korea's top diplomat in Kremlin"),
            ("ap_via_googlenews", "Russian President Putin meets with North Korean foreign minister in latest high-level diplomacy"),
        ],
    ),
    (
        "spain_champions_return_madrid",
        [
            ("ctk_ceskenoviny", "Fotbaloví mistři světa přistáli v Madridu, čekají je oslavy"),
            ("ap_via_googlenews", "Spain’s World Cup champions return home for royal welcome and parade through Madrid"),
        ],
    ),
    (
        "us_gas_prices_four_dollars",
        [
            ("reuters_via_googlenews", "US pump prices cross $4 again on renewed Middle East fighting"),
            ("ap_via_googlenews", "US gas prices back up to an average of $4 a gallon again as the US and Iran launch attacks"),
        ],
    ),
    (
        "philippines_south_china_sea",
        [
            ("aktuality.sk", "Filipínskeho námorníka zranil obušok čínskej stráže. Nový nebezpečný stret v napätom Juhočínskom mori"),
            ("reuters_via_googlenews", "China, Philippines trade accusations over South China Sea encounter"),
        ],
    ),
    (
        "ukraine_russian_attacks_six_killed",
        [
            ("ctk_ceskenoviny", "Ukrajina informuje o nejméně šesti zabitých při ruských útocích"),
            ("ap_via_googlenews", "Russian attacks kill 6 in Kyiv and other cities and expose gaps in Ukraine’s air defenses"),
        ],
    ),
]
