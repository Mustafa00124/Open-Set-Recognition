"""Curated ImageNet-64 subset definitions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class ImageNetClassSpec:
    class_id: int
    wnid: str
    name: str
    split: str

    @property
    def slug(self) -> str:
        return _slug(self.name)

    @property
    def folder(self) -> str:
        return f"{self.class_id:03d}_{self.slug}"

    def to_dict(self) -> dict:
        return asdict(self) | {"slug": self.slug, "folder": self.folder}


def _slug(text: str) -> str:
    out = []
    last_sep = False
    for ch in str(text).lower():
        if ch.isalnum():
            out.append(ch)
            last_sep = False
        elif not last_sep:
            out.append("_")
            last_sep = True
    return "".join(out).strip("_")


IMAGENET_CLASSES: tuple[ImageNetClassSpec, ...] = (
    ImageNetClassSpec(0, "n02123045", "Tabby Cat", "known"),
    ImageNetClassSpec(1, "n02119022", "Red Fox", "known"),
    ImageNetClassSpec(2, "n02701002", "Ambulance", "known"),
    ImageNetClassSpec(3, "n03345487", "Fire Truck", "known"),
    ImageNetClassSpec(4, "n03481172", "Hammer", "known"),
    ImageNetClassSpec(5, "n04154565", "Screwdriver", "known"),
    ImageNetClassSpec(6, "n07697537", "Hotdog", "known"),
    ImageNetClassSpec(7, "n07753592", "Banana", "known"),
    ImageNetClassSpec(8, "n04479046", "Trench Coat", "known"),
    ImageNetClassSpec(9, "n03595614", "T-Shirt", "known"),
    ImageNetClassSpec(10, "n02123159", "Tiger Cat", "unknown_high"),
    ImageNetClassSpec(11, "n02123394", "Persian Cat", "unknown_high"),
    ImageNetClassSpec(12, "n02123597", "Siamese Cat", "unknown_high"),
    ImageNetClassSpec(13, "n02124075", "Egyptian Cat", "unknown_high"),
    ImageNetClassSpec(14, "n02125311", "Cougar", "unknown_high"),
    ImageNetClassSpec(15, "n02127052", "Lynx", "unknown_high"),
    ImageNetClassSpec(16, "n02128385", "Leopard", "unknown_high"),
    ImageNetClassSpec(17, "n02128757", "Snow Leopard", "unknown_high"),
    ImageNetClassSpec(18, "n02128925", "Jaguar", "unknown_high"),
    ImageNetClassSpec(19, "n02129604", "Tiger", "unknown_high"),
    ImageNetClassSpec(20, "n02119789", "Kit Fox", "unknown_high"),
    ImageNetClassSpec(21, "n02120079", "Arctic Fox", "unknown_high"),
    ImageNetClassSpec(22, "n02120505", "Grey Fox", "unknown_high"),
    ImageNetClassSpec(23, "n02114367", "Timber Wolf", "unknown_high"),
    ImageNetClassSpec(24, "n02114548", "White Wolf", "unknown_high"),
    ImageNetClassSpec(25, "n02114712", "Red Wolf", "unknown_high"),
    ImageNetClassSpec(26, "n02114855", "Coyote", "unknown_high"),
    ImageNetClassSpec(27, "n02115641", "Dingo", "unknown_high"),
    ImageNetClassSpec(28, "n02115913", "Dhole", "unknown_high"),
    ImageNetClassSpec(29, "n02116738", "African Hunting Dog", "unknown_high"),
    ImageNetClassSpec(30, "n03344393", "Fireboat", "unknown_high"),
    ImageNetClassSpec(31, "n03977966", "Police Van", "unknown_high"),
    ImageNetClassSpec(32, "n04461696", "Tow Truck", "unknown_high"),
    ImageNetClassSpec(33, "n03417042", "Garbage Truck", "unknown_high"),
    ImageNetClassSpec(34, "n03930630", "Pickup Truck", "unknown_high"),
    ImageNetClassSpec(35, "n03796401", "Moving Van", "unknown_high"),
    ImageNetClassSpec(36, "n03498962", "Hatchet", "unknown_high"),
    ImageNetClassSpec(37, "n03000684", "Chain Saw", "unknown_high"),
    ImageNetClassSpec(38, "n03995372", "Power Drill", "unknown_high"),
    ImageNetClassSpec(39, "n04208210", "Shovel", "unknown_high"),
    ImageNetClassSpec(40, "n03954731", "Carpenter's Plane", "unknown_high"),
    ImageNetClassSpec(41, "n02966687", "Tool Kit", "unknown_high"),
    ImageNetClassSpec(42, "n07697313", "Cheeseburger", "unknown_high"),
    ImageNetClassSpec(43, "n07880968", "Burrito", "unknown_high"),
    ImageNetClassSpec(44, "n07753275", "Pineapple", "unknown_high"),
    ImageNetClassSpec(45, "n07749582", "Lemon", "unknown_high"),
    ImageNetClassSpec(46, "n03404251", "Fur Coat", "unknown_high"),
    ImageNetClassSpec(47, "n03630383", "Lab Coat", "unknown_high"),
    ImageNetClassSpec(48, "n04370456", "Sweatshirt", "unknown_high"),
    ImageNetClassSpec(49, "n04350905", "Suit", "unknown_high"),
    ImageNetClassSpec(50, "n02132136", "Brown Bear", "unknown_medium"),
    ImageNetClassSpec(51, "n02133161", "American Black Bear", "unknown_medium"),
    ImageNetClassSpec(52, "n02509815", "Red Panda", "unknown_medium"),
    ImageNetClassSpec(53, "n02137549", "Mongoose", "unknown_medium"),
    ImageNetClassSpec(54, "n02138441", "Meerkat", "unknown_medium"),
    ImageNetClassSpec(55, "n02444819", "Otter", "unknown_medium"),
    ImageNetClassSpec(56, "n02447366", "Badger", "unknown_medium"),
    ImageNetClassSpec(57, "n02325366", "Rabbit", "unknown_medium"),
    ImageNetClassSpec(58, "n02326432", "Hare", "unknown_medium"),
    ImageNetClassSpec(59, "n02356798", "Fox Squirrel", "unknown_medium"),
    ImageNetClassSpec(60, "n02930766", "Taxi", "unknown_medium"),
    ImageNetClassSpec(61, "n03594945", "Jeep", "unknown_medium"),
    ImageNetClassSpec(62, "n03770679", "Minivan", "unknown_medium"),
    ImageNetClassSpec(63, "n04146614", "School Bus", "unknown_medium"),
    ImageNetClassSpec(64, "n04285008", "Sports Car", "unknown_medium"),
    ImageNetClassSpec(65, "n04465501", "Tractor", "unknown_medium"),
    ImageNetClassSpec(66, "n04467665", "Trailer Truck", "unknown_medium"),
    ImageNetClassSpec(67, "n04252077", "Snowmobile", "unknown_medium"),
    ImageNetClassSpec(68, "n03804744", "Nail", "unknown_medium"),
    ImageNetClassSpec(69, "n04153751", "Screw", "unknown_medium"),
    ImageNetClassSpec(70, "n03874599", "Padlock", "unknown_medium"),
    ImageNetClassSpec(71, "n03970156", "Plunger", "unknown_medium"),
    ImageNetClassSpec(72, "n02906734", "Broom", "unknown_medium"),
    ImageNetClassSpec(73, "n03584829", "Iron", "unknown_medium"),
    ImageNetClassSpec(74, "n07693725", "Bagel", "unknown_medium"),
    ImageNetClassSpec(75, "n07695742", "Pretzel", "unknown_medium"),
    ImageNetClassSpec(76, "n07742313", "Granny Smith Apple", "unknown_medium"),
    ImageNetClassSpec(77, "n07745940", "Strawberry", "unknown_medium"),
    ImageNetClassSpec(78, "n02963159", "Cardigan", "unknown_medium"),
    ImageNetClassSpec(79, "n03594734", "Blue Jeans", "unknown_medium"),
    ImageNetClassSpec(80, "n01910747", "Jellyfish", "unknown_low"),
    ImageNetClassSpec(81, "n01917289", "Brain Coral", "unknown_low"),
    ImageNetClassSpec(82, "n02317335", "Starfish", "unknown_low"),
    ImageNetClassSpec(83, "n02319095", "Sea Urchin", "unknown_low"),
    ImageNetClassSpec(84, "n02321529", "Sea Cucumber", "unknown_low"),
    ImageNetClassSpec(85, "n09256479", "Coral Reef", "unknown_low"),
    ImageNetClassSpec(86, "n09288635", "Geyser", "unknown_low"),
    ImageNetClassSpec(87, "n09472597", "Volcano", "unknown_low"),
    ImageNetClassSpec(88, "n09246464", "Cliff", "unknown_low"),
    ImageNetClassSpec(89, "n09468604", "Valley", "unknown_low"),
    ImageNetClassSpec(90, "n01806143", "Peacock", "unknown_low"),
    ImageNetClassSpec(91, "n02007558", "Flamingo", "unknown_low"),
    ImageNetClassSpec(92, "n01843383", "Toucan", "unknown_low"),
    ImageNetClassSpec(93, "n01695060", "Komodo Dragon", "unknown_low"),
    ImageNetClassSpec(94, "n01770393", "Scorpion", "unknown_low"),
    ImageNetClassSpec(95, "n02980441", "Castle", "unknown_low"),
    ImageNetClassSpec(96, "n03028079", "Church", "unknown_low"),
    ImageNetClassSpec(97, "n03781244", "Monastery", "unknown_low"),
    ImageNetClassSpec(98, "n03788195", "Mosque", "unknown_low"),
    ImageNetClassSpec(99, "n03661043", "Library", "unknown_low"),
    ImageNetClassSpec(100, "n03956157", "Planetarium", "unknown_low"),
    ImageNetClassSpec(101, "n02814860", "Lighthouse", "unknown_low"),
    ImageNetClassSpec(102, "n02676566", "Acoustic Guitar", "unknown_low"),
    ImageNetClassSpec(103, "n03452741", "Grand Piano", "unknown_low"),
    ImageNetClassSpec(104, "n02672831", "Accordion", "unknown_low"),
    ImageNetClassSpec(105, "n04141076", "Saxophone", "unknown_low"),
    ImageNetClassSpec(106, "n04536866", "Violin", "unknown_low"),
    ImageNetClassSpec(107, "n03642806", "Laptop", "unknown_low"),
    ImageNetClassSpec(108, "n03085013", "Computer Keyboard", "unknown_low"),
    ImageNetClassSpec(109, "n04404412", "Television", "unknown_low"),
)

PONCHO_KNOWN_SPEC = ImageNetClassSpec(8, "n03980874", "Poncho", "known")
IMAGENET_POOL_TRAIN_COUNTS = {"v1000": 1000, "v500": 500}
IMAGENET_TEST_IMAGES_PER_CLASS = 300
IMAGENET_KNOWN_CLASSES = tuple(range(10))
IMAGENET_POOL_CLASSES = {
    "A": tuple(range(10)),
    "B": (4, 5),
    "C": (0, 9),
    "D": (1, 2),
    "E": (4, 5, 7),
    "F": (0, 9, 7),
    "G": (1, 2, 7),
    "H": (4, 5, 3),
    "I": (0, 9, 3),
    "J": (1, 2, 3),
}
IMAGENET_DUMMY_POOLS = tuple(IMAGENET_POOL_CLASSES.keys())
IMAGENET_POOL_ALIASES = {
    "canonical": "canonical",
    "fulltrain": "canonical",
    "full-train": "canonical",
    "1000": "v1000",
    "500": "v500",
    "pool_v1000": "v1000",
    "pool_v500": "v500",
}


def normalize_imagenet_pool(pool: str | None) -> str:
    key = str(pool or "v1000").strip().lower()
    return IMAGENET_POOL_ALIASES.get(key, key)


def resolve_imagenet_data_pool(pool: str | None = None, pool_version: str | None = None) -> str:
    """Return the physical data variant folder for an ImageNet run.

    Dashboard result pools are dummy pool labels A..J crossed with variants
    v1000/v500. The on-disk subset only differs by variant, so A-v1000,
    B-v1000, ... all read from data/imagenet/v1000.
    """
    version_key = normalize_imagenet_pool(pool_version)
    if version_key == "canonical":
        return "canonical"
    if version_key in IMAGENET_POOL_TRAIN_COUNTS:
        return version_key
    pool_key = normalize_imagenet_pool(pool)
    if pool_key == "canonical":
        return "canonical"
    if pool_key in IMAGENET_POOL_TRAIN_COUNTS:
        return pool_key
    return "v1000"


def imagenet_classes_for_pool(pool: str | None = "v1000") -> tuple[ImageNetClassSpec, ...]:
    pool_key = normalize_imagenet_pool(pool)
    classes = list(IMAGENET_CLASSES)
    if pool_key == "v1000":
        classes[8] = PONCHO_KNOWN_SPEC
    if pool_key not in IMAGENET_POOL_TRAIN_COUNTS:
        raise ValueError(f"Unsupported ImageNet pool: {pool!r}. Expected one of {sorted(IMAGENET_POOL_TRAIN_COUNTS)}.")
    return tuple(classes)


def imagenet_class_names(pool: str | None = "v1000") -> dict[int, str]:
    return {spec.class_id: spec.name for spec in imagenet_classes_for_pool(pool)}


def imagenet_wnids(pool: str | None = "v1000") -> set[str]:
    return {spec.wnid for spec in imagenet_classes_for_pool(pool)}


def imagenet_known_classes_value() -> str:
    return ",".join(str(i) for i in IMAGENET_KNOWN_CLASSES)


def imagenet_manifest_dict(pool: str | None = "v1000") -> dict:
    pool_key = normalize_imagenet_pool(pool)
    data_pool_key = pool_key if pool_key in IMAGENET_POOL_TRAIN_COUNTS else "v1000"
    return {
        "dataset": "imagenet",
        "pool": pool_key,
        "image_size": 64,
        "known_classes": list(IMAGENET_POOL_CLASSES.get(str(pool_key).upper(), IMAGENET_KNOWN_CLASSES)),
        "train_images_per_known_class": IMAGENET_POOL_TRAIN_COUNTS[data_pool_key],
        "test_images_per_class": IMAGENET_TEST_IMAGES_PER_CLASS,
        "classes": [spec.to_dict() for spec in imagenet_classes_for_pool(data_pool_key)],
    }


def folder_to_class_id(folder_name: str, pool: str | None = "v1000") -> int:
    prefix = str(folder_name).split("_", 1)[0]
    try:
        class_id = int(prefix)
    except ValueError as exc:
        raise ValueError(f"ImageNet subset folder must start with a numeric class id: {folder_name}") from exc
    valid = {spec.class_id for spec in imagenet_classes_for_pool(pool)}
    if class_id not in valid:
        raise ValueError(f"ImageNet subset folder class id {class_id} is not in manifest.")
    return class_id


def specs_by_wnid(specs: Iterable[ImageNetClassSpec]) -> dict[str, ImageNetClassSpec]:
    return {spec.wnid: spec for spec in specs}
