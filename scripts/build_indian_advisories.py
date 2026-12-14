import json
from pathlib import Path

CONFIG_DIR = Path(r"C:\Users\prana\agri-vision-ai\config")
ADVISORY_PATH = CONFIG_DIR / "advisory_db.json"
LABELS_PATH = CONFIG_DIR / "labels.json"

with open(ADVISORY_PATH, "r", encoding="utf-8") as f:
    advisory = json.load(f)

# 1. Remove Raspberry, Blueberry, Squash
to_delete = [k for k in advisory.keys() if any(k.lower().startswith(c) for c in ["raspberry", "blueberry", "squash"])]
for k in to_delete:
    del advisory[k]
print(f"Removed {len(to_delete)} excluded crop entries.")

# 2. Add complete Indian crops advisories
new_advisories = {
    # === RICE ===
    "Rice___Bacterial_Leaf_Blight": {
        "crop": "Rice",
        "condition": "Bacterial Leaf Blight (Xanthomonas oryzae)",
        "symptoms": "Water-soaked lesions on leaf margins turning yellow-white and drying up wavy-edged.",
        "organic_remedy": "Apply fresh cow dung extract (20%) or neem seed kernel extract (NSKE 5%). Drain standing water for 3-4 days.",
        "organic_remedies": ["Fresh cow dung slurry spray (20%)", "Neem Seed Kernel Extract (NSKE 5%)", "Pseudomonas fluorescens bio-agent"],
        "chemical_remedy": "Foliar spray of Copper Hydroxide (2.5 g/L) + Streptocycline (0.1 g/L) during early lesion emergence.",
        "chemical_remedies": ["Streptocycline 0.1g/L", "Copper Hydroxide 2.5g/L", "Kasugamycin 2ml/L"],
        "prevention": "Avoid excess nitrogen fertilizer; split urea application; use resistant varieties like IR64 or Swarna Sub1."
    },
    "Rice___Blast": {
        "crop": "Rice",
        "condition": "Rice Blast (Magnaporthe oryzae)",
        "symptoms": "Spindle-shaped or eye-shaped lesions with gray centers and dark brown margins on leaves and neck.",
        "organic_remedy": "Spray Trichoderma viride (5 g/L) or botanical extract (Adhatoda vasica / Tulsi).",
        "organic_remedies": ["Trichoderma viride 5g/L", "Panchagavya foliar spray (3%)", "Pseudomonas seed soak"],
        "chemical_remedy": "Tricyclazole 75 WP (0.6 g/L) or Isoprothiolane 40 EC (1.5 ml/L) at tillering and panicle emergence.",
        "chemical_remedies": ["Tricyclazole 75 WP 0.6g/L", "Isoprothiolane 40 EC 1.5ml/L", "Kasugamycin 2ml/L"],
        "prevention": "Ensure balanced potassic fertilization; avoid late planting; maintain clean irrigation channels."
    },
    "Rice___Brown_Spot": {
        "crop": "Rice",
        "condition": "Brown Spot (Bipolaris oryzae)",
        "symptoms": "Small oval, dark brown spots scattered over leaves resembling sesame seeds, causing leaf chlorosis.",
        "organic_remedy": "Spray Pseudomonas fluorescens (10 g/L) or Jeevamrutha foliar spray.",
        "organic_remedies": ["Pseudomonas fluorescens 10g/L", "Neem cake soil application", "Jeevamrutha (10%)"],
        "chemical_remedy": "Spray Mancozeb 75 WP (2 g/L) or Propiconazole 25 EC (1 ml/L).",
        "chemical_remedies": ["Mancozeb 75 WP 2g/L", "Propiconazole 25 EC 1ml/L", "Carbendazim + Mancozeb"],
        "prevention": "Rectify potassium and micronutrient (silicon, zinc) deficiencies; seed treatment with Thiram before sowing."
    },
    "Rice___Leaf_Smut": {
        "crop": "Rice",
        "condition": "Leaf Smut (Entyloma oryzae)",
        "symptoms": "Small, angular black spots on leaf blades with powdery fungal masses that break through epidermis.",
        "organic_remedy": "Clean field bunds; apply vermicompost tea to strengthen foliar cuticle.",
        "organic_remedies": ["Vermicompost tea spray", "Neem oil 3ml/L"],
        "chemical_remedy": "Apply Propiconazole (1 ml/L) or Copper Oxychloride (2.5 g/L).",
        "chemical_remedies": ["Propiconazole 25 EC 1ml/L", "Copper Oxychloride 2.5g/L"],
        "prevention": "Deep summer plowing to bury teliospores; balanced N:P:K fertilization."
    },
    "Rice___Healthy": {
        "crop": "Rice",
        "condition": "Healthy",
        "symptoms": "Erect, vibrant green paddy leaves with healthy tillers and no fungal lesions.",
        "organic_remedy": "No disease detected. Continue Azospirillum and PSB bio-fertilizer application.",
        "organic_remedies": ["Azospirillum bio-fertilizer", "Phosphorus Solubilizing Bacteria (PSB)"],
        "chemical_remedy": "No chemical treatment required.",
        "chemical_remedies": ["None required"],
        "prevention": "Maintain intermittent wetting and drying (AWD) water management."
    },

    # === WHEAT ===
    "Wheat___Stripe_Rust": {
        "crop": "Wheat",
        "condition": "Stripe / Yellow Rust (Puccinia striiformis)",
        "symptoms": "Narrow yellow-orange powdery pustules arranged in distinct parallel stripes along leaf veins.",
        "organic_remedy": "Spray sour buttermilk (chaas, 5%) + hing (asafoetida) spray; sow early to escape high humidity.",
        "organic_remedies": ["Sour buttermilk (5%) + Hing spray", "Trichoderma harzianum foliar spray"],
        "chemical_remedy": "Propiconazole 25 EC (Tilt, 1 ml/L) or Tebuconazole 25.9 EC (1 ml/L) immediately upon noticing first stripe.",
        "chemical_remedies": ["Propiconazole 25 EC (Tilt) 1ml/L", "Tebuconazole 25.9 EC 1ml/L", "Azoxystrobin 1ml/L"],
        "prevention": "Adopt rust-resistant wheat varieties (DBW 187, DBW 222, HD 3226, PBW 725); scout fields weekly in Jan-Feb."
    },
    "Wheat___Septoria": {
        "crop": "Wheat",
        "condition": "Septoria Leaf Blotch (Septoria tritici)",
        "symptoms": "Irregular yellow-brown necrotic patches with tiny black fruiting bodies (pycnidia) embedded on foliage.",
        "organic_remedy": "Apply bio-fungicide Bacillus subtilis or Trichoderma viride.",
        "organic_remedies": ["Bacillus subtilis foliar spray", "Trichoderma viride 5g/L"],
        "chemical_remedy": "Spray Epoxiconazole or Pyraclostrobin + Fluxapyroxad at flag leaf emergence.",
        "chemical_remedies": ["Epoxiconazole 1ml/L", "Azoxystrobin + Difenoconazole", "Mancozeb 2g/L"],
        "prevention": "Rotate wheat with non-graminaceous crops (mustard, chickpea); bury wheat stubble post-harvest."
    },
    "Wheat___Healthy": {
        "crop": "Wheat",
        "condition": "Healthy",
        "symptoms": "Sturdy emerald green wheat tillers with vigorous flag leaf emergence and no rust pustules.",
        "organic_remedy": "Maintain regular irrigation during crown root initiation (CRI) and booting stages.",
        "organic_remedies": ["Compost tea", "Zinc sulfate foliar feed"],
        "chemical_remedy": "No chemical application required.",
        "chemical_remedies": ["None required"],
        "prevention": "Follow recommended seed rate (100 kg/ha) and timely sowing (first fortnight of November)."
    },

    # === SUGARCANE ===
    "Sugarcane___Red_Rot": {
        "crop": "Sugarcane",
        "condition": "Red Rot (Colletotrichum falcatum)",
        "symptoms": "Third or fourth leaf from crown withers; spindle turns pale; split stalk reveals reddened pith with white transverse bands.",
        "organic_remedy": "Dip setts in Trichoderma viride slurry (10 g/L) before planting; uproot and burn infected stools.",
        "organic_remedies": ["Trichoderma viride sett treatment", "Crop rotation with rice or green manure (sunnhemp)"],
        "chemical_remedy": "Sett treatment with Carbendazim 50 WP (1 g/L for 15 mins) or hot water treatment (52°C for 30 mins).",
        "chemical_remedies": ["Carbendazim 50 WP sett dip", "Thiophanate Methyl 1g/L"],
        "prevention": "Plant certified red-rot resistant varieties; avoid ratoon cropping in infected plots; improve field drainage."
    },
    "Sugarcane___Rust": {
        "crop": "Sugarcane",
        "condition": "Sugarcane Rust (Puccinia melanocephala)",
        "symptoms": "Small elongated yellowish spots turning reddish-brown pustules on both upper and lower leaf surfaces.",
        "organic_remedy": "Spray mineral oil / neem oil emulsion (5 ml/L); avoid excessive nitrogen.",
        "organic_remedies": ["Neem oil 5ml/L", "Sulfur bio-spray"],
        "chemical_remedy": "Mancozeb 75 WP (2 g/L) or Propiconazole 25 EC (1 ml/L) on early detection.",
        "chemical_remedies": ["Mancozeb 75 WP 2g/L", "Propiconazole 25 EC 1ml/L", "Hexaconazole 1ml/L"],
        "prevention": "Ensure wider row spacing (120-150 cm); detrashed lower senescent leaves to improve aeration."
    },
    "Sugarcane___Mosaic": {
        "crop": "Sugarcane",
        "condition": "Sugarcane Mosaic Virus (SCMV)",
        "symptoms": "Contrasting light green/yellowish chlorotic streaks and patches against dark green leaf background.",
        "organic_remedy": "Rogue infected plants immediately; plant barrier crops like maize to divert aphid vectors.",
        "organic_remedies": ["Rogue and bury infected stools", "Yellow sticky traps for aphid monitoring"],
        "chemical_remedy": "Control aphid vectors with Thiamethoxam 25 WG (0.3 g/L) or Imidacloprid 17.8 SL (0.5 ml/L).",
        "chemical_remedies": ["Thiamethoxam 25 WG 0.3g/L", "Imidacloprid 17.8 SL 0.5ml/L"],
        "prevention": "Plant virus-free tissue culture seedcane; avoid planting setts from infected fields."
    },
    "Sugarcane___Yellow_Leaf": {
        "crop": "Sugarcane",
        "condition": "Sugarcane Yellow Leaf Virus (SCYLV)",
        "symptoms": "Intense yellowing of midrib on 3rd to 6th leaves progressing to leaf blade drying.",
        "organic_remedy": "Soil application of micronutrient mixture (Fe, Zn, Mn) to reduce stress; remove diseased clumps.",
        "organic_remedies": ["Micronutrient foliar spray", "Organic compost mulching"],
        "chemical_remedy": "Vector control using Acetamiprid 20 SP (0.5 g/L) to eliminate cane aphids.",
        "chemical_remedies": ["Acetamiprid 20 SP 0.5g/L", "Dimethoate 30 EC 1.5ml/L"],
        "prevention": "Use tissue-cultured planting materials; avoid drought stress during grand growth period."
    },
    "Sugarcane___Healthy": {
        "crop": "Sugarcane",
        "condition": "Healthy",
        "symptoms": "Tall vigorous stalks with deep green, arching foliage and uniform girth.",
        "organic_remedy": "Maintain regular trash mulching and earthing-up operations.",
        "organic_remedies": ["Trash mulching", "Gluconacetobacter bio-fertilizer"],
        "chemical_remedy": "No chemical spray needed.",
        "chemical_remedies": ["None required"],
        "prevention": "Ensure adequate irrigation and balanced NPK (250:115:115 kg/ha)."
    },

    # === LADY FINGER / OKRA (BHINDI) ===
    "Okra___Yellow_Vein_Mosaic_Virus": {
        "crop": "Lady Finger (Okra)",
        "condition": "Yellow Vein Mosaic Virus (YVMV)",
        "symptoms": "Interlacing yellow veins and vein clearing on leaves; stunted plant with small, yellowish chlorotic fruits.",
        "organic_remedy": "Install yellow sticky traps (15/acre); spray Neem oil (5 ml/L) weekly to kill whitefly nymphs.",
        "organic_remedies": ["Yellow sticky traps (15/acre)", "Neem oil 5ml/L weekly", "Beauveria bassiana bio-pesticide 5g/L"],
        "chemical_remedy": "Spray Diafenthiuron 50 WP (1 g/L) or Acetamiprid 20 SP (0.3 g/L) to manage vector whitefly (Bemisia tabaci).",
        "chemical_remedies": ["Diafenthiuron 50 WP 1g/L", "Acetamiprid 20 SP 0.3g/L", "Thiamethoxam 25 WG 0.3g/L"],
        "prevention": "Sow resistant hybrids (Arka Anamika, Parbhani Kranti, Kashi Kranti); rogue infected plants immediately."
    },
    "Okra___Cercospora_Leaf_Spot": {
        "crop": "Lady Finger (Okra)",
        "condition": "Cercospora Leaf Spot (Cercospora malayensis)",
        "symptoms": "Brown, angular to circular necrotic spots with gray centers causing premature defoliation.",
        "organic_remedy": "Remove lower infected foliage; spray copper oxychloride (3 g/L) or cow urine spray (10%).",
        "organic_remedies": ["Copper Oxychloride 3g/L", "Cow urine spray (10%)", "Neem leaf decoction"],
        "chemical_remedy": "Spray Chlorothalonil 75 WP (2 g/L) or Carbendazim 50 WP (1 g/L) on lower leaves.",
        "chemical_remedies": ["Chlorothalonil 75 WP 2g/L", "Carbendazim 50 WP 1g/L", "Mancozeb 2g/L"],
        "prevention": "Avoid dense spacing (keep 60x30 cm); avoid overhead sprinkler irrigation."
    },
    "Okra___Phyllosticta_Leaf_Spot": {
        "crop": "Lady Finger (Okra)",
        "condition": "Phyllosticta Leaf Spot",
        "symptoms": "Circular brown lesions on leaves, often dropping out to form 'shot-hole' appearance.",
        "organic_remedy": "Prune and destroy infected leaves; spray Trichoderma viride.",
        "organic_remedies": ["Trichoderma viride 5g/L", "Neem oil 3ml/L"],
        "chemical_remedy": "Spray Mancozeb 75 WP (2.5 g/L) or Copper Hydroxide (2 g/L).",
        "chemical_remedies": ["Mancozeb 75 WP 2.5g/L", "Copper Hydroxide 2g/L"],
        "prevention": "Maintain clean weeding around okra beds; rotate with cereals or legumes."
    },
    "Okra___Healthy": {
        "crop": "Lady Finger (Okra)",
        "condition": "Healthy",
        "symptoms": "Broad, dark green palmate leaves with healthy flower buds and tender green pods.",
        "organic_remedy": "Apply vermicompost and neem cake at root zone.",
        "organic_remedies": ["Vermicompost root drench", "Neem cake soil enrichment"],
        "chemical_remedy": "No chemical spray needed.",
        "chemical_remedies": ["None required"],
        "prevention": "Ensure drip irrigation and regular scouting for jassids/whiteflies."
    },

    # === ONION ===
    "Onion___Purple_Blotch": {
        "crop": "Onion",
        "condition": "Purple Blotch (Alternaria porri)",
        "symptoms": "Small, sunken, water-soaked lesions on leaves turning purple-brown with concentric rings, breaking foliage.",
        "organic_remedy": "Spray fermented garlic-chili extract or Trichoderma harzianum (5 g/L).",
        "organic_remedies": ["Garlic-chili extract", "Trichoderma harzianum 5g/L", "Neem oil 5ml/L"],
        "chemical_remedy": "Spray Difenoconazole 25 EC (1 ml/L) or Mancozeb 75 WP (2.5 g/L) with sticking agent (Triton/sandovit).",
        "chemical_remedies": ["Difenoconazole 25 EC 1ml/L", "Mancozeb 75 WP 2.5g/L", "Azoxystrobin + Tebuconazole 1ml/L"],
        "prevention": "Plant on raised beds for drainage; avoid late evening irrigation; follow 3-year crop rotation."
    },
    "Onion___Stemphylium_Leaf_Blight": {
        "crop": "Onion",
        "condition": "Stemphylium Leaf Blight (Stemphylium vesicarium)",
        "symptoms": "Small, light yellow to brown ovate spots merging into elongated brown blighted patches on leaf tips.",
        "organic_remedy": "Apply Bacillus subtilis foliar spray; improve soil potassium to boost leaf cuticle resilience.",
        "organic_remedies": ["Bacillus subtilis spray", "Potash foliar spray (K2SO4 1%)"],
        "chemical_remedy": "Spray Pyraclostrobin 20 WG (1 g/L) or Iprodione 50 WP (2 g/L).",
        "chemical_remedies": ["Pyraclostrobin 20 WG 1g/L", "Iprodione 50 WP 2g/L", "Chlorothalonil 2g/L"],
        "prevention": "Treat onion seedlings in Carbendazim solution (0.1%) for 15 minutes before transplanting."
    },
    "Onion___Iris_Yellow_Virus": {
        "crop": "Onion",
        "condition": "Iris Yellow Spot Virus (IYSV)",
        "symptoms": "Diamond-shaped, straw-colored to white chlorotic lesions on onion scapes and leaves.",
        "organic_remedy": "Control thrips vectors with blue sticky traps (15/acre) and entomopathogenic Verticillium lecanii.",
        "organic_remedies": ["Blue sticky traps for thrips", "Verticillium lecanii 5g/L", "Neem oil 5ml/L"],
        "chemical_remedy": "Spray Fipronil 5 SC (1.5 ml/L) or Spinetoram 11.7 SC (0.8 ml/L) to control vector onion thrips.",
        "chemical_remedies": ["Fipronil 5 SC 1.5ml/L", "Spinetoram 11.7 SC 0.8ml/L", "Spinosad 45 SC 0.3ml/L"],
        "prevention": "Eliminate volunteer onions and weeds; avoid planting onion downwind from older infected fields."
    },
    "Onion___Healthy": {
        "crop": "Onion",
        "condition": "Healthy",
        "symptoms": "Upright, tubular bluish-green leaves with vigorous bulb expansion and no tip dieback.",
        "organic_remedy": "Maintain regular hoeing and weed control.",
        "organic_remedies": ["Humic acid root drench", "Seaweed extract spray"],
        "chemical_remedy": "No chemical application required.",
        "chemical_remedies": ["None required"],
        "prevention": "Ensure balanced nutrition (N:P:K:S 100:50:50:30 kg/ha)."
    },

    # === CAULIFLOWER ===
    "Cauliflower___Black_Rot": {
        "crop": "Cauliflower",
        "condition": "Black Rot (Xanthomonas campestris)",
        "symptoms": "V-shaped yellow chlorotic lesions starting at leaf margins with blackened veins.",
        "organic_remedy": "Hot water seed treatment (50°C for 25 minutes); spray Pseudomonas fluorescens (10 g/L).",
        "organic_remedies": ["Hot water seed soak (50°C, 25 mins)", "Pseudomonas fluorescens 10g/L", "Copper bio-fungicide"],
        "chemical_remedy": "Spray Copper Oxychloride 50 WP (2.5 g/L) mixed with Streptocycline (0.1 g/L).",
        "chemical_remedies": ["Copper Oxychloride 2.5g/L + Streptocycline 0.1g/L", "Copper Hydroxide 2g/L"],
        "prevention": "Practice 3-year crop rotation with non-cruciferous crops; avoid working in wet fields."
    },
    "Cauliflower___Insect_Hole": {
        "crop": "Cauliflower",
        "condition": "Caterpillar / Diamondback Moth Pest Damage",
        "symptoms": "Irregular holes chewed through leaves, skeletonized foliage, presence of frass/caterpillars.",
        "organic_remedy": "Install pheromone traps for Diamondback Moth (DBM); spray Bacillus thuringiensis (Bt) @ 2 g/L.",
        "organic_remedies": ["Bacillus thuringiensis (Bt) 2g/L", "Pheromone traps for DBM", "Neem seed kernel extract (NSKE 5%)"],
        "chemical_remedy": "Spray Chlorantraniliprole 18.5 SC (Coragen, 0.3 ml/L) or Emamectin Benzoate 5 SG (0.5 g/L).",
        "chemical_remedies": ["Chlorantraniliprole 18.5 SC 0.3ml/L", "Emamectin Benzoate 5 SG 0.5g/L", "Spinosad 45 SC 0.3ml/L"],
        "prevention": "Grow mustard as a trap crop (2 rows of mustard for every 25 rows of cauliflower)."
    },
    "Cauliflower___Healthy": {
        "crop": "Cauliflower",
        "condition": "Healthy",
        "symptoms": "Broad waxy bluish-green outer leaves protecting clean, compact white curd.",
        "organic_remedy": "Blanch curd by tying outer leaves; maintain adequate soil moisture.",
        "organic_remedies": ["Vermicompost mulching", "Bone meal soil feed"],
        "chemical_remedy": "No chemical application required.",
        "chemical_remedies": ["None required"],
        "prevention": "Apply Borax (10 kg/ha) to prevent curd browning."
    },

    # === CABBAGE ===
    "Cabbage___Alternaria_Leaf_Spot": {
        "crop": "Cabbage",
        "condition": "Alternaria Leaf Spot (Alternaria brassicae)",
        "symptoms": "Small brown to black circular lesions expanding into concentric zonate rings with yellow halo.",
        "organic_remedy": "Spray Trichoderma harzianum (5 g/L) or garlic bulb extract (5%).",
        "organic_remedies": ["Trichoderma harzianum 5g/L", "Garlic extract spray", "Neem oil 5ml/L"],
        "chemical_remedy": "Spray Mancozeb 75 WP (2 g/L) or Iprodione 50 WP (1.5 g/L) on outer leaves.",
        "chemical_remedies": ["Mancozeb 75 WP 2g/L", "Iprodione 50 WP 1.5g/L", "Difenoconazole 1ml/L"],
        "prevention": "Use certified disease-free seeds; avoid overhead irrigation; clean crop residues."
    },
    "Cabbage___Black_Rot": {
        "crop": "Cabbage",
        "condition": "Black Rot (Xanthomonas campestris)",
        "symptoms": "V-shaped marginal yellowing with blackened leaf veins extending towards head.",
        "organic_remedy": "Hot water seed soak; spray sour curd + hing solution; rogue infected plants.",
        "organic_remedies": ["Hot water seed soak", "Sour curd + Hing spray", "Pseudomonas fluorescens 10g/L"],
        "chemical_remedy": "Copper Hydroxide 53.8 WG (2 g/L) + Streptocycline (0.1 g/L) at 10-day intervals.",
        "chemical_remedies": ["Copper Hydroxide 2g/L + Streptocycline 0.1g/L", "Kasugamycin 2ml/L"],
        "prevention": "3-year crop rotation; use black-rot tolerant hybrids (e.g., Rare Ball, Saint)."
    },
    "Cabbage___Downy_Mildew": {
        "crop": "Cabbage",
        "condition": "Downy Mildew (Peronospora parasitica)",
        "symptoms": "Yellowish angular patches on upper leaf surface with white fluffy fungal growth beneath.",
        "organic_remedy": "Spray baking soda solution (5 g/L) with horticultural oil; widen plant spacing.",
        "organic_remedies": ["Baking soda solution (5g/L)", "Trichoderma viride 5g/L"],
        "chemical_remedy": "Spray Metalaxyl 8% + Mancozeb 64% WP (Ridomil Gold, 2 g/L).",
        "chemical_remedies": ["Metalaxyl + Mancozeb (Ridomil Gold) 2g/L", "Cymoxanil + Mancozeb 2g/L"],
        "prevention": "Ensure good drainage; avoid high relative humidity in cabbage beds."
    },
    "Cabbage___Aphid_Pest_Damage": {
        "crop": "Cabbage",
        "condition": "Cabbage Aphid Infestation (Brevicoryne brassicae)",
        "symptoms": "Clusters of grayish-green aphids sucking sap on undersides of leaves, causing curling and crinkling.",
        "organic_remedy": "Spray insecticidal soap or Neem oil (5 ml/L); release ladybird beetle predators.",
        "organic_remedies": ["Insecticidal soap spray", "Neem oil 5ml/L", "Ladybird beetles biocontrol"],
        "chemical_remedy": "Spray Acetamiprid 20 SP (0.5 g/L) or Flonicamid 50 WG (0.3 g/L).",
        "chemical_remedies": ["Acetamiprid 20 SP 0.5g/L", "Flonicamid 50 WG 0.3g/L", "Imidacloprid 17.8 SL 0.5ml/L"],
        "prevention": "Install yellow sticky traps; inspect crop regularly at early vegetative stage."
    },
    "Cabbage___Club_Root": {
        "crop": "Cabbage",
        "condition": "Clubroot (Plasmodiophora brassicae)",
        "symptoms": "Daytime wilting of leaves despite moist soil; swollen, distorted club-like root galling.",
        "organic_remedy": "Apply agricultural lime to raise soil pH to 7.2 or above; drench with bio-agent Trichoderma.",
        "organic_remedies": ["Liming soil (pH > 7.2)", "Trichoderma root drenching"],
        "chemical_remedy": "Fluazinam (Omega) or Cyazofamid soil drenching during transplanting.",
        "chemical_remedies": ["Cyazofamid drench", "Fluazinam drench"],
        "prevention": "Strict sanitation; disinfect footwear and equipment; long crop rotation (5-7 years)."
    },
    "Cabbage___Bacterial_Spot_Rot": {
        "crop": "Cabbage",
        "condition": "Bacterial Soft Rot (Pectobacterium carotovorum)",
        "symptoms": "Water-soaked soft lesions rotting into foul-smelling mushy tissue on head and outer leaves.",
        "organic_remedy": "Harvest immediately; remove rotting leaves; disinfect tools with 10% bleach.",
        "organic_remedies": ["Prompt removal and burial of infected heads", "Tool sterilization"],
        "chemical_remedy": "Copper Oxychloride (2.5 g/L) + Streptocycline (0.1 g/L) preventive spray.",
        "chemical_remedies": ["Copper Oxychloride 2.5g/L", "Streptocycline 0.1g/L"],
        "prevention": "Avoid harvesting during wet weather; prevent mechanical damage or caterpillar wounds."
    },
    "Cabbage___Ring_Spot": {
        "crop": "Cabbage",
        "condition": "Ring Spot (Mycosphaerella brassicicola)",
        "symptoms": "Circular dark spots with tiny black fruiting bodies in concentric rings on older leaves.",
        "organic_remedy": "Remove older senescent leaves; spray neem extract.",
        "organic_remedies": ["Neem extract (5%)", "Canopy pruning"],
        "chemical_remedy": "Spray Mancozeb (2 g/L) or Chlorothalonil (2 g/L).",
        "chemical_remedies": ["Mancozeb 2g/L", "Chlorothalonil 2g/L"],
        "prevention": "Ensure good air circulation; rotate with non-host crops."
    },
    "Cabbage___Healthy": {
        "crop": "Cabbage",
        "condition": "Healthy",
        "symptoms": "Firm, compact cabbage head surrounded by healthy, clean waxy green foliage.",
        "organic_remedy": "Maintain regular mulching and drip irrigation.",
        "organic_remedies": ["Organic mulching", "Balanced vermicompost top-dressing"],
        "chemical_remedy": "No chemical application required.",
        "chemical_remedies": ["None required"],
        "prevention": "Balanced nutrition (150:100:100 kg NPK/ha) and timely harvesting."
    },

    # === SPINACH (PALAK) ===
    "Spinach___Downy_Mildew": {
        "crop": "Spinach",
        "condition": "Downy Mildew (Peronospora effusa)",
        "symptoms": "Dull yellow chlorotic patches on leaf surface with purplish-gray downy sporulation underneath.",
        "organic_remedy": "Spray copper bio-fungicide or cow urine extract (10%); ensure wide row spacing.",
        "organic_remedies": ["Cow urine extract (10%)", "Copper bio-fungicide 2g/L", "Wide row spacing for aeration"],
        "chemical_remedy": "Spray Metalaxyl-M + Mancozeb (2 g/L) or Mandipropamid 23.4 SC (0.8 ml/L).",
        "chemical_remedies": ["Metalaxyl + Mancozeb 2g/L", "Mandipropamid 0.8ml/L", "Fosetyl-Al 2.5g/L"],
        "prevention": "Sow downy-mildew resistant varieties; avoid overhead sprinkler watering in late afternoon."
    },
    "Spinach___Anthracnose": {
        "crop": "Spinach",
        "condition": "Anthracnose (Colletotrichum dematium)",
        "symptoms": "Small, water-soaked, circular to oval lesions drying into papery tan spots with black setae.",
        "organic_remedy": "Apply Trichoderma viride (5 g/L) foliar spray; rogue infected leaves.",
        "organic_remedies": ["Trichoderma viride 5g/L", "Neem seed kernel extract (NSKE 5%)"],
        "chemical_remedy": "Spray Azoxystrobin 23 SC (1 ml/L) or Mancozeb 75 WP (2 g/L).",
        "chemical_remedies": ["Azoxystrobin 23 SC 1ml/L", "Mancozeb 75 WP 2g/L"],
        "prevention": "Ensure well-drained raised beds; clean field tools between harvests."
    },
    "Spinach___Bacterial_Spot": {
        "crop": "Spinach",
        "condition": "Bacterial Leaf Spot (Pseudomonas syringae)",
        "symptoms": "Small, water-soaked dark spots turning necrotic and translucent, surrounded by yellow halos.",
        "organic_remedy": "Spray bio-agent Bacillus subtilis; avoid harvesting during dewy mornings.",
        "organic_remedies": ["Bacillus subtilis spray", "Avoid handling wet plants"],
        "chemical_remedy": "Copper Hydroxide 53.8 WG (1.5 g/L) spray at initial symptom onset.",
        "chemical_remedies": ["Copper Hydroxide 1.5g/L", "Streptocycline 0.05g/L"],
        "prevention": "Use certified pathogen-free seeds; rotate with root vegetables or cereals."
    },
    "Spinach___Pest_Damage": {
        "crop": "Spinach",
        "condition": "Leafminer / Caterpillar Damage",
        "symptoms": "Winding serpentine white mines or irregular chewed holes across leaf lamina.",
        "organic_remedy": "Spray Neem oil (5 ml/L); handpick leafminer infested leaves; install yellow sticky cards.",
        "organic_remedies": ["Neem oil 5ml/L", "Yellow sticky traps", "Removal of mined leaves"],
        "chemical_remedy": "Spray Spinosad 45 SC (0.3 ml/L) or Abamectin 1.9 EC (0.5 ml/L).",
        "chemical_remedies": ["Spinosad 45 SC 0.3ml/L", "Abamectin 1.9 EC 0.5ml/L"],
        "prevention": "Use fine insect mesh netting (40-mesh) over spinach raised beds."
    },
    "Spinach___Healthy": {
        "crop": "Spinach",
        "condition": "Healthy",
        "symptoms": "Lush, crisp, dark green succulent leaves with thick tender petioles and no lesions.",
        "organic_remedy": "Apply vermicompost and liquid seaweed fertilizer for rapid vegetative growth.",
        "organic_remedies": ["Vermicompost top-dressing", "Liquid seaweed extract"],
        "chemical_remedy": "No chemical application required.",
        "chemical_remedies": ["None required"],
        "prevention": "Ensure frequent light irrigations and harvest leaves before flowering (bolting)."
    }
}

for k, v in new_advisories.items():
    advisory[k] = v

with open(ADVISORY_PATH, "w", encoding="utf-8") as f:
    json.dump(advisory, f, indent=2)

print(f"Updated {ADVISORY_PATH} successfully with {len(advisory)} total agronomic advisory entries!")
