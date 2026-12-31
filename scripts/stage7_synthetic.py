"""Build the 1,024 Stage 7 training prompts on CPU.

python -B scripts/stage7_synthetic.py --out outputs/stage7_20261228/synthetic/prompts.jsonl
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

if __package__:
    from . import prepare_router_data as router
else:
    import prepare_router_data as router


ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("interaction", "objects", "architecture", "composition")
PER_CATEGORY = 256

# Each action works with all four subjects in its own setting.
SOLO = (
    ("At a produce stall", ("peach", "lemon", "plum", "pear"),
     ("lifts a {item} from a crate with curved fingers",
      "turns a {item} between both hands to inspect its skin",
      "holds a paper bag open while lowering a {item} inside",
      "sets a {item} on the center of a scale with two fingertips")),
    ("In a bright laundromat", ("bath towel", "pillowcase", "cotton shirt", "dish towel"),
     ("pulls a damp {item} through the round washer door",
      "clips a {item} to a line while stretching its edge flat",
      "folds a {item} lengthwise with the corners pinched together",
      "smooths a {item} across a counter with both palms")),
    ("At a garden bench", ("basil seedling", "marigold", "young fern", "small mint plant"),
     ("eases a {item} out of a tilted nursery pot into a waiting palm",
      "cups the root ball of a {item} just above a hole in the soil",
      "presses compost around a {item} with the fingertips of both hands",
      "steadies a {item} while pushing a wooden marker into the soil beside it")),
    ("Inside a bakery", ("sesame bun", "cinnamon roll", "croissant", "small baguette"),
     ("uses hinged tongs to lift a {item} from a tray",
      "slides a flat spatula beneath a {item} on a cooling rack",
      "wraps a {item} in paper by tucking the loose end underneath",
      "breaks a {item} in half with both hands, exposing the crumb")),
    ("At a packing station", ("shoe box", "parcel", "book wrapped in paper", "small carton"),
     ("runs a strip of tape down the seam of a {item}",
      "holds a {item} on edge while slipping string underneath",
      "peels a round sticker from its backing and presses it onto a {item}",
      "grips a {item} by opposite corners to lower it into a shipping bin")),
    ("Beside a sunny window", ("striped cushion", "wool pillow", "velvet cushion", "linen pillow"),
     ("presses a dent into the center of a {item} with a flat hand",
      "pinches the seam of a {item} between finger and thumb",
      "fluffs a {item} by pushing its sides together with both hands",
      "tucks a {item} between the sofa arm and the backrest")),
    ("At a writing desk", ("notebook", "travel journal", "sketchbook", "photo album"),
     ("turns a page of a {item} by lifting its top corner",
      "slips a ribbon between the pages of a {item} while holding it open",
      "presses a paper tab onto the edge of a page in a {item}",
      "flattens the center fold of a {item} with two fingers")),
    ("In a craft studio", ("felt star", "paper flower", "fabric leaf", "cardboard circle"),
     ("uses tweezers to position a {item} on a collage",
      "brushes paste onto the back of a {item} held down by one fingertip",
      "presses a {item} onto a blank card with the heel of one hand",
      "lifts a {item} from a shallow tray with a thumb and forefinger")),
    ("At a kitchen island", ("carrot", "cucumber", "potato", "zucchini"),
     ("scrubs a {item} with a small brush over a bowl of water",
      "holds a {item} by one end and draws a peeler along its skin",
      "passes a {item} across a box grater while gripping the top handle",
      "rubs a {item} dry inside a folded cloth with both hands")),
    ("On a practice court", ("tennis ball", "rubber ball", "foam ball", "small handball"),
     ("catches a {item} between cupped hands at waist height",
      "bounces a {item} with one palm just above the rising ball",
      "reaches into a mesh bag to retrieve a {item} while holding the rim open",
      "releases a {item} in an underhand toss with the wrist turned upward")),
    ("At a sewing table", ("linen cuff", "denim pocket", "cotton patch", "canvas strap"),
     ("lines up a {item} with the edge of a paper pattern",
      "guides a {item} beneath a sewing machine foot with both hands",
      "folds a narrow hem along a {item} and presses the fold with a thumbnail",
      "holds a {item} flat while marking its edge with chalk")),
    ("In a sunny kitchen", ("jar of honey", "jar of jam", "jar of olives", "jar of mustard"),
     ("braces a {item} with one hand and twists the lid with the other",
      "dips a teaspoon into a {item} while steadying the glass base",
      "wipes the open rim of a {item} with a folded napkin",
      "aligns a loose metal lid over a {item} held against the counter")),
)

PAIRS = (
    ("In a furniture workshop", ("wide pine board", "cabinet door", "long shelf", "tabletop"),
     ("lift a {item} together by its opposite ends",
      "lower a {item} onto two trestles, each supporting one end from below",
      "stretch a tape measure between the far corners of a {item}",
      "sand opposite edges of a {item} with separate sanding blocks")),
    ("At a neighborhood market", ("basket of rolls", "tray of peaches", "box of apples", "crate of pears"),
     ("pass a {item} across the counter with hands supporting opposite sides",
      "carry a {item} between them with bent elbows and level forearms",
      "hold the edges of a cloth over a {item} to cover it together",
      "reach into a {item} from opposite sides, each picking up one piece")),
    ("In a design studio", ("large floor plan", "paper map", "long drawing", "wide landscape print"),
     ("unroll a {item} across a table, each holding one curling end",
      "pin a {item} to a cork wall by its upper corners",
      "point at different details on a {item} with extended index fingers",
      "hold a {item} upright between them with four hands spaced along the edges")),
    ("At a campsite", ("canvas tarp", "picnic blanket", "groundsheet", "quilt"),
     ("shake out a {item} while gripping its corners at hip level",
      "roll up a {item} side by side, palms pressing down on the growing roll",
      "lift opposite edges of a {item} to bring them together for a fold",
      "kneel at opposite ends of a {item} and pull its corners flat on the grass")),
)

SHIRTS = ("a green work shirt", "a navy polo shirt", "a checked overshirt", "a gray sweatshirt")
OUTFITS = ("blue and tan jackets", "red and gray shirts", "green and white sweaters", "denim and canvas shirts")
HAND_VIEWS = (
    "A side view includes the wrists and the object",
    "Soft daylight picks out the fingers at the point of contact",
    "The hands and forearms fill the foreground",
    "A three-quarter view shows the bent fingers and sleeve edges",
    "The hands stand out against a softly lit background",
    "The camera frames the gesture from elbow to fingertip",
    "Side lighting separates the fingers from the surface",
    "A slightly elevated view keeps the entire gesture in focus",
)


def interactions():
    for packs, person, subjects in ((SOLO, "an adult", SHIRTS), (PAIRS, "two adults", OUTFITS)):
        for group, (place, items, actions) in enumerate(packs):
            for i, item in enumerate(items):
                for j, action in enumerate(actions):
                    top = subjects[(i + j + group) % len(subjects)]
                    view = HAND_VIEWS[(3 * i + j + group) % len(HAND_VIEWS)]
                    yield f"{place}, {person} in {top} and trousers {action.format(item=item)}. {view}."


# Keep the setting with the subject and describe only parts shared by the family.
OBJECTS = (
    (("a hiking pack on a boulder", "a canvas backpack on a bench",
      "a nylon daypack on a locker room floor", "a laptop backpack on a desk"),
     ("Two padded straps curve from the top seam to the lower corners",
      "A carrying loop arches between the upper strap anchors",
      "A side pocket stretches around the lower half of a water bottle",
      "A buckle joins a broad shoulder strap to a narrow adjustable strap")),
    (("a blue sneaker on a gym mat", "a leather hiking boot on a log",
      "a lace-up work boot on concrete", "a running shoe on a track"),
     ("The laces cross back and forth through two rows of eyelets",
      "The tongue rises between the laced sides above the toe box",
      "A thick sole follows the curve of the toe and wraps around the heel",
      "The padded collar curves around the opening behind the tongue")),
    (("a porcelain teapot on a tray", "a steel coffee pot on a counter",
      "a stoneware teapot on linen", "a copper kettle on a stove"),
     ("A fitted lid sits inside the rim with a small knob on top",
      "The hollow spout tapers from a wide base to a narrow pouring lip",
      "A side handle forms a loop opposite the spout",
      "The lid rests upside down next to the pot, revealing the circular opening")),
    (("a wristwatch with a leather strap on a dresser", "a canvas strap watch on a desk",
      "an analog sports watch with a rubber strap on a towel", "a small analog watch on velvet"),
     ("A metal buckle pin lines up with the holes along the opposite strap",
      "Two narrow bands attach to opposite sides of the round case",
      "The minute hand extends past the shorter hour hand from the same center",
      "A small winding crown projects from the right edge of the dial case")),
    (("a pair of studio headphones by a mixing desk", "a pair of travel headphones on a seat",
      "a black gaming headset beside a keyboard", "a pair of silver headphones on a shelf"),
     ("An arched headband connects the two ear cups",
      "Two padded oval cushions face one another across an open gap",
      "A narrow metal slider extends from each end of the headband",
      "A cable plugs into the lower edge of the left ear cup and curls onto the surface")),
    (("a round wall clock in a kitchen", "a wooden clock above a mantel",
      "a station clock on a brick wall", "a round office clock by a window"),
     ("Twelve short tick marks follow the rim of the plain dial",
      "The long hand points straight up and the short hand points right",
      "A thin red second hand crosses two dark hands at the central pin",
      "The front glass is set inside a raised circular frame")),
    (("a wooden toolbox on a workbench", "a rectangular sewing box beside a machine",
      "a small travel trunk on a rug", "a hinged jewelry box on a dresser"),
     ("Two brass hinges connect the raised lid to the back edge",
      "A metal clasp on the closed lid fits over a catch on the front panel",
      "An open lid reveals a shallow lift-out tray resting on two inside ledges",
      "Metal corner caps wrap the edges of the rectangular base")),
    (("a yellow suitcase on a hotel floor", "a small rolling bag on a station platform",
      "a hard-shell suitcase by a doorway", "a wheeled carry-on beside a travel bag"),
     ("Twin telescoping rods rise to meet a single horizontal grip",
      "Two small wheels sit in recessed housings at the bottom corners",
      "A zipper track runs around the curved edge of the closed case",
      "The short carrying handle folds flat between two mounts on top")),
    (("a wooden pepper mill on a dining table", "a steel salt grinder on a kitchen shelf",
      "a tall spice mill beside a mortar", "a clear pepper grinder on a chopping board"),
     ("A narrow seam separates the turning head from the barrel",
      "A small metal knob sits on the axis of the rounded top",
      "The body narrows in the middle and flares into a flat round base",
      "The mill lies on its side with a grinding cone centered inside the toothed bottom ring")),
    (("a canvas belt on a worktable", "a brown leather belt on denim",
      "a braided belt on a stool", "a narrow dress belt on a bedspread"),
     ("The loose end passes through the rectangular buckle and doubles back",
      "A keeper loop holds the free end against the strap",
      "The metal tongue pivots around the short bar of the buckle",
      "The coiled strap makes two nested loops with the buckle on the outside")),
    (("a desktop tape dispenser on a counter", "a clear tape holder on a craft table",
      "a heavy packing tape dispenser on a bench", "a red tape dispenser beside a notebook"),
     ("The roll turns on a short spindle across the side walls",
      "A strip of tape stretches from the top of the roll to the front lip",
      "A serrated metal edge spans the raised front end",
      "A hollow cardboard core fits around the removable plastic hub")),
    (("a French press on a breakfast tray", "a glass coffee press on a windowsill",
      "a steel-framed coffee press on a cafe counter", "a small tea press beside a saucer"),
     ("The plunger rod runs through the lid to a round mesh filter halfway down the glass",
      "A curved handle joins the metal frame on the side opposite the pouring lip",
      "A circular metal band wraps the glass cylinder just under the rim",
      "The filter rests flat near the bottom with the plunger knob just above the lid")),
    (("a wooden acoustic guitar on a stand", "a concert ukulele on a folded blanket",
      "a classical guitar against a studio wall", "a small travel guitar on a seat"),
     ("Parallel strings span the sound hole between the neck and the bridge",
      "The strings fan outward from the nut to tuning pegs on the headstock",
      "Thin frets cross the fingerboard at progressively shorter intervals toward the body",
      "The curved waist leads to a broad lower body with a raised wooden bridge")),
    (("a white kitchen blender on a counter", "a glass jar blender at a juice bar",
      "a smoothie blender beside a fruit bowl", "a compact countertop blender on a shelf"),
     ("The clear jug locks into a round collar above the motor housing",
      "A removable center cap fits into the middle of the broad lid",
      "The pouring corner faces away from the tall loop handle",
      "The empty jug reveals short angled blades around a central hub at its base")),
    (("a folding ruler on a carpenter's bench", "a wooden measuring rule on a plank",
      "a yellow folding rule on a concrete floor", "a jointed ruler beside a tool bag"),
     ("Three straight sections open into a zigzag joined by round pivot pins",
      "Two linked sections meet at a right angle over a sheet of paper",
      "The flat segments fold into a stack with alternating hinges at either end",
      "One segment swings away from the stack around a single exposed rivet")),
    (("a wire dish rack beside a sink", "a steel dish drainer on a kitchen island",
      "a countertop plate rack beside a towel", "a compact drying rack on a draining board"),
     ("Four blue plates stand upright in separate slots between wire dividers",
      "A small perforated utensil basket hangs from the outside rail",
      "Repeated bent wire loops meet two long parallel bars at the base",
      "The feet rest inside a shallow rectangular drip tray with a sloped lip")),
)

ARCHITECTURE = (
    (("a bakery storefront on a narrow street", "a neighborhood bookstore on a corner",
      "a street-level flower shop", "a small cafe facing a plaza"),
     ("A recessed glass door sits between two projecting display windows",
      "A striped canvas awning stretches between hinged arms above the storefront",
      "A row of small transom windows lines up over the door and display panes",
      "The tiled entrance floor meets the sidewalk along a shallow stone threshold")),
    (("a slate roof on a cottage", "a tiled roof on a farmhouse",
      "a red clay roof above a courtyard", "a steep shingled roof on a lodge"),
     ("A brick chimney rises through the roof with metal flashing around its base",
      "A single dormer projects from the slope with a small ridge of its own",
      "A rectangular skylight sits flush with the sloping roof surface",
      "Overlapping courses descend toward a gutter along the bottom edge")),
    (("a brick apartment block", "a concrete office tower",
      "a terracotta hotel facade", "a modern residential building"),
     ("Three vertical stacks of windows line up across five floors",
      "Deep window recesses reveal the thickness of the outer wall",
      "Projecting sunshades run horizontally just above each row of windows",
      "Two adjoining walls meet at a corner where the window sills stay level")),
    (("a timber cabin in a clearing", "a lakeside boathouse",
      "a small coastal cottage", "a wooden studio in a garden"),
     ("Rainwater flows from a gutter through a bent pipe into a barrel",
      "Vertical siding stops above a raised foundation of stacked stones",
      "An open porch extends across the front under a lower roof",
      "A pair of shutters swings outward from the sides of a square window")),
    (("a hotel lobby", "a municipal library foyer", "a spacious theater lobby", "a gallery entrance hall"),
     ("Twin escalators rise beside one another to a broad opening in the floor above",
      "A revolving glass door has three radial partitions inside a curved enclosure",
      "A bank of three elevator doors sits flush with a polished stone wall",
      "Suspended lights hang at matching heights beneath a grid of ceiling panels")),
    (("an empty basketball gym", "an indoor tennis hall", "a sports arena", "a community recreation hall"),
     ("Rows of retractable seats step down toward the edge of the court",
      "Curved steel frames span the playing area from wall to wall",
      "High strip windows run beneath the roof on opposite sides of the court",
      "Two sets of painted boundary lines meet at right angles on the floor")),
    (("a warehouse loading bay", "a distribution depot", "a factory shipping entrance",
      "a loading dock behind a grocery store"),
     ("A sloping concrete ramp rises alongside a raised freight platform",
      "A ribbed metal shutter rolls into a housing above a wide opening",
      "Two thick rubber bumpers flank a steel dock plate at the platform edge",
      "Diagonal braces support a projecting roof over the loading doors")),
    (("a public reading room", "a private study with tall windows",
      "a quiet university library", "a bookshop interior"),
     ("Built-in bookshelves wrap around a corner with matching shelf heights",
      "A rolling ladder hooks onto a brass rail above the bookshelves",
      "A deep window seat fits between two floor-to-ceiling bookcases",
      "Parallel shelving units frame a central aisle ending at a tall window")),
    (("a sunlit apartment kitchen", "a compact cottage kitchen",
      "a modern kitchen in a loft", "a renovated farmhouse kitchen"),
     ("An L-shaped counter turns the corner beneath two runs of wall cabinets",
      "A broad range hood tapers into a vent pipe above the cooktop",
      "A square sink fits into the worktop directly below a divided window",
      "A tiled backsplash continues behind the counter and stops at the underside of the cabinets")),
    (("a roof terrace on a hotel", "a paved terrace above a garage",
      "a rooftop garden on a residential block", "a sunny office roof deck"),
     ("A low parapet turns at a right angle around the outside corner",
      "A pergola casts evenly spaced shadows from its slats across the paving",
      "Raised planter boxes follow the perimeter, leaving a wide path down the middle",
      "Sliding glass doors open onto the terrace along two parallel recessed tracks")),
    (("a multilevel parking garage", "an open concrete parking structure",
      "a parking deck beside an office building", "a covered parking level below a mall"),
     ("A sloping vehicle ramp joins two flat decks beneath a rectangular ceiling opening",
      "Pairs of painted parking lines meet a row of low wheel stops",
      "Square columns rise from concrete bases to thick horizontal beams",
      "Two overhead pipes run parallel before bending down the same column")),
    (("a hillside orchard", "a terraced city park", "a sloping botanical garden",
      "a landscaped hillside beside a campus"),
     ("A stone retaining wall holds back the higher ground beside a footpath",
      "A stepped drainage channel follows the steepest slope between low curbs",
      "A gravel path forks at a triangular planting bed and rejoins beyond it",
      "A timber pergola follows a level path with paired posts on either side")),
    (("a harbor promenade", "a lakeside esplanade", "a riverside park", "a canal-side walkway"),
     ("Stone steps descend from the path to a landing just above the water",
      "A paved path follows the top of a curved stone embankment",
      "A floating dock connects to the shore by a short hinged metal ramp",
      "A line of short posts linked by hanging chains marks the water's edge")),
    (("a brick pedestrian underpass", "a tiled subway access tunnel",
      "a narrow walk-through tunnel beneath a road", "a passage under a railway embankment"),
     ("Two floor drains follow the edges of the walkway toward the bright exit",
      "A row of lights follows the center of the ceiling from entrance to exit",
      "The side walls flare outward where the passage opens onto a broad sidewalk",
      "A metal conduit follows the wall before bending around the corner at the exit")),
    (("a paved residential lane", "a stone pedestrian street", "a cobbled town square",
      "a brick courtyard outside a cafe"),
     ("A round drain cover interrupts the paving with smaller stones cut to fit around it",
      "Two contrasting bands of paving cross at right angles around a square inset",
      "A narrow channel down the middle leads rainwater into a rectangular grate",
      "A lowered section of curb slopes gently between two raised ends")),
    (("a public conservatory entrance", "a museum ticket hall",
      "a railway station atrium", "a shopping arcade entrance"),
     ("A glass dome rests on a circular rim above a square hall",
      "A barrel-shaped skylight spans the hall with metal ribs following the curve",
      "Tall panes form a glazed corner where two vertical window grids meet",
      "A suspended glass canopy hangs from paired steel rods above the entrance doors")),
)

OBJECT_VIEWS = (
    "A close photograph of", "A three-quarter view of", "A detailed still life featuring",
    "An angled close-up of", "Soft window light falls on", "A tightly framed photograph of",
    "Side lighting reveals the contours of", "A clear product photograph of",
)
BUILDING_VIEWS = (
    "An architectural photograph of", "A wide view of", "Soft daylight illuminates",
    "A view across", "An oblique view of", "Late afternoon light falls on",
    "A detailed view of", "A wide-angle photograph of",
)


def studies(families, views):
    for group, (subjects, details) in enumerate(families):
        for i, subject in enumerate(subjects):
            for j, detail in enumerate(details):
                view = views[(group + i + 3 * j) % len(views)]
                yield f"{view} {subject}. {detail}."


# All nouns below have regular -s plurals. Each pair occurs once per setting.
STILL_LIFES = (
    ("a breakfast table", ("red apple", "buttered roll", "blue bowl", "white egg"),
     ("steel spoon", "green pear", "striped napkin", "plain saucer")),
    ("a potting bench", ("clay pot", "green seedling", "yellow flower", "blue planter"),
     ("wooden marker", "flat stone", "brown seed packet", "white pebble")),
    ("a stationery counter", ("black pen", "pink eraser", "spiral notebook", "yellow pencil"),
     ("brass clip", "wooden ruler", "blue folder", "white envelope")),
    ("a bakery display tray", ("poppy seed roll", "plain croissant", "chocolate muffin", "round cookie"),
     ("glazed donut", "fruit tart", "almond biscuit", "square brownie")),
    ("a beach blanket", ("striped towel", "red sun hat", "white sandal", "blue water bottle"),
     ("woven bag", "orange ball", "large seashell", "green flip-flop")),
    ("a craft mat", ("wooden bead", "round button", "paper star", "purple pompom"),
     ("felt heart", "gold ribbon bow", "silver bell", "blue fabric flower")),
    ("a grocer's wooden counter", ("green pepper", "purple onion", "orange carrot", "brown mushroom"),
     ("red beet", "yellow lemon", "garlic bulb", "small cucumber")),
    ("a workshop bench", ("steel bolt", "brass screw", "small drill bit", "silver washer"),
     ("black rubber ring", "wooden peg", "hexagonal nut", "red plastic cap")),
    ("a picnic table", ("clear bottle", "yellow plate", "folded napkin", "red lunch bag"),
     ("green apple", "wooden fork", "round bread roll", "blue tumbler")),
    ("a bathroom shelf", ("rolled towel", "white soap bar", "amber bottle", "blue soap tray"),
     ("green comb", "cream jar", "cotton pad", "pink sponge")),
    ("a bookshop display table", ("red hardcover book", "thin paperback", "blue journal", "pocket guide"),
     ("linen bookmark", "folded map", "blank postcard", "small calendar")),
    ("a sports equipment cart", ("yellow tennis ball", "orange practice cone", "blue foam block", "red beanbag"),
     ("green wristband", "rolled gym towel", "black training glove", "metal whistle")),
    ("a fabric shop counter", ("red thread spool", "striped fabric square", "white lace collar", "silk bow"),
     ("blue zipper", "wooden button", "gold thimble", "folded ribbon")),
    ("a candle shop shelf", ("ivory pillar candle", "green glass jar", "round wax candle", "blue candle tin"),
     ("brass holder", "white ceramic plate", "red taper candle", "small copper bowl")),
    ("a pottery display shelf", ("glazed vase", "blue jug", "white pitcher", "speckled bowl"),
     ("square tile", "clay pot", "green saucer", "brown flowerpot")),
    ("a game table", ("yellow cube", "blue pawn", "green token", "wooden disc"),
     ("red cone", "silver counter", "white marble", "purple block")),
)
NUMBERS = ("one", "two", "three", "four")
LAYOUTS = (
    "On {place}, {a} {be} to the left of {b}. A clear gap separates the groups.",
    "A front view of {place} shows {a} on the right and {b} on the left, each item fully visible.",
    "Viewed from above, {place} holds {a} along the near edge and {b} along the far edge.",
    "In a still life on {place}, {a} {be} just behind {b}. The high camera angle reveals every item.",
    "On {place}, {a} {be} near the center, with {b} in the far right corner.",
    "A diagonal arrangement on {place} runs from {a} at the lower left to {b} at the upper right.",
    "A photograph of {place} shows {a} in the foreground, with {b} farther back to the left.",
    "Soft side light separates {a} on the far left from {b} in the middle of {place}.",
)


def counted(item, index):
    return f"{NUMBERS[index]} {item}" + ("s" if index else "")


def compositions():
    for group, (place, left, right) in enumerate(STILL_LIFES):
        for i, first in enumerate(left):
            for j, second in enumerate(right):
                n, m = (j + group) % 4, (i + group) % 4
                layout = LAYOUTS[(group + 3 * i + j) % len(LAYOUTS)]
                yield layout.format(place=place, a=counted(first, n), b=counted(second, m),
                                    be="are" if n else "is")


def generate():
    streams = (interactions(), studies(OBJECTS, OBJECT_VIEWS),
               studies(ARCHITECTURE, BUILDING_VIEWS), compositions())
    rows = []
    for category, prompts in zip(CATEGORIES, streams, strict=True):
        for index, prompt in enumerate(prompts, start=1):
            rows.append(dict(prompt_id=f"synthetic-{category}-{index:03d}", category=category,
                             prompt=prompt, seed=7_000_001 + len(rows)))
    random.Random(20261228).shuffle(rows)
    return rows


def references(root=ROOT):
    """Read evaluation texts only for rejection. Never use them to fill templates."""
    texts = {}

    def include(path, prompts, expected=None):
        if not prompts or (expected and len(prompts) != expected):
            raise ValueError(f"{path}: expected {expected or 'nonempty'} prompts, found {len(prompts)}")
        for prompt in prompts:
            if not isinstance(prompt, str) or not router.normalize(prompt):
                raise ValueError(f"{path}: invalid prompt")
            texts.setdefault(prompt, path.name)

    def jsonl(path, expected=None):
        include(path, [json.loads(line)["prompt"] for line in path.read_text(encoding="utf-8").splitlines()],
                expected)

    data = root / "data"
    jsonl(data / "structure_20261228.jsonl", 120)
    examples = root / "outputs/thesis_check_20261228/prompts.json"
    if examples.is_file():
        include(examples, json.loads(examples.read_text(encoding="utf-8")), 6)
    geneval = data / "benchmarks/geneval/prompts"
    jsonl(geneval / "evaluation_metadata.jsonl", 553)
    plain = geneval / "generation_prompts.txt"
    if plain.is_file():
        include(plain, plain.read_text(encoding="utf-8").splitlines(), 553)

    # The full source covers unsampled tasks as well as every frozen router split.
    benchmark = data / "benchmarks/T2I-CompBench"
    inventory = root / "outputs/router_20261225/data_v3/prompts.jsonl"
    if benchmark.is_dir():
        sources, _ = router.read_sources(benchmark)
        include(benchmark, [row["prompt"] for row in sources.values()], 8000)
    elif not inventory.is_file():
        raise FileNotFoundError(f"Need the router source {benchmark} or its frozen inventory {inventory}")
    files = sorted(data.glob("router_*/prompts.jsonl"))
    files.extend(sorted((root / "outputs").glob("router_*/*/*prompts.jsonl")))
    for path in files:
        jsonl(path, 2960 if path == inventory else None)
    return texts


def phrases(prompt, length):
    words = router.normalize(prompt).split()
    return {tuple(words[i:i + length]) for i in range(len(words) - length + 1)}


def validate(rows, held_out):
    if Counter(r["category"] for r in rows) != {c: PER_CATEGORY for c in CATEGORIES}:
        raise ValueError("Expected 256 rows per category")
    for key in ("prompt_id", "seed"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key}")

    # Use the same near-duplicate rules as the router split, including reordered
    # attributes and one-word changes. Also reject long copied fragments.
    sources = {f"ref-{i}": {"prompt": prompt} for i, prompt in enumerate(held_out)}
    blocked = {}
    for prompt in held_out:
        # Short counting tasks can be embedded verbatim in a longer caption.
        length = min(8, len(router.normalize(prompt).split()))
        blocked.setdefault(length, set()).update(phrases(prompt, length))
    sources.update({r["prompt_id"]: r for r in rows})
    groups = router.near_groups(sources)
    owners = {groups[f"ref-{i}"]: source for i, source in enumerate(held_out.values())}
    for row in rows:
        pid = row["prompt_id"]
        group = groups[pid]
        if group in owners:
            raise ValueError(f"Duplicate or near duplicate: {pid} and {owners[group]}")
        owners[group] = pid
        for length, forbidden in blocked.items():
            if phrases(row["prompt"], length) & forbidden:
                raise ValueError(f"{pid} shares a held-out phrase of {length} words")


def write(out, root=ROOT):
    rows = generate()
    held_out = references(root)
    validate(rows, held_out)
    raw = router.jsonl(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with out.open("xb") as stream:
            stream.write(raw)
    except FileExistsError:
        if not out.is_file() or out.read_bytes() != raw:
            raise ValueError(f"Refusing to overwrite different content at {out}")
    print(f"{out} ({len(rows)} prompts, checked {len(held_out)} reference texts, sha256={router.sha256(raw)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Destination JSONL file")
    args = parser.parse_args()
    write(args.out)


if __name__ == "__main__":
    main()
