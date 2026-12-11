"""Article screening, cleanup and title aliases for the Cohort-3 holdout."""

import re
import unicodedata

WIKI_REV = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SKIP_TITLE_RE = re.compile(
    r"^(?:List of |Index of |Outline of |Timeline of |History of .*(?:season|team)|"
    r"\d{4}[-–]\d{2,4} |\d{4} in |Deaths in )",
    re.I,
)
SKIP_SUBSTR_RE = re.compile(
    r"\((?:disambiguation|film|album|song|TV series|video game|novel|comics|band|footballer|actor|musician|politician|cricketer|baseball|basketball)\)$|"
    r"\b(?:discography|filmography|bibliography|electoral history|season|championship|tournament|World Cup|Olympics)\b",
    re.I,
)
TAIL_HEADING_RE = re.compile(
    r"\n(?:See also|References|Notes|External links|Further reading|Bibliography|Sources|Citations)\s*\n",
    re.I,
)
NON_SUBJECT = re.compile(
    r"\b(?:murders?|killings?|attacks?|assaults?|bombings?|shootings?|"
    r"massacres?|hostage|battle|regiment|school|olympiad|soccer|cricket|tennis|"
    r"pornograph\w*|erotic|journal|newsletter|conspiracy theory|film|anime|"
    r"board game|roller coaster|resort|magazine|lobby|executives' association)\b|"
    r"\((?:book|group|band|business|company|newspaper|album|song|sport)\)",
    re.I,
)
RISK = re.compile(
    r"\b(?:weapons?|warheads?|ammunition|firearms?|gunpowder|missiles?|grenades?|"
    r"explosiv\w*|detonat\w*|bomb(?:s|ing|er)?|ballistic\w*|munitions?|rifles?|"
    r"artillery|sabotage|assassinat\w*|ambush\w*|terroris\w*|combat|stealth aircraft|"
    r"chemical warfare|biowarfare|armaments?|small arms|shooting range|silencers?|"
    r"pistols?|rifling|guns?|gunsho\w*|warfare|fighter aircraft|propellants?|"
    r"booby trap|incendiary|exploding|smokeless powder|shaped charge|torpedoes?|"
    r"nuclear (?:reactor|fuel|fission|enrichment)|uranium enrichment|"
    r"toxins?|nerve agents?|poison gas|pathogen\w*|vir(?:us|uses|al|ion|ology)|"
    r"bacteriophag\w*|infectious|virulen\w*|plasmids?|transfect\w*|"
    r"genetic(?:ally)? engineer\w*|genome edit\w*|gene edit\w*|recombinant|"
    r"oligonucleotid\w*|crispr|synthetic biology|antibiotic resistance|gene synthesis|"
    r"bioengineer\w*|transgenic|bacillus anthracis|anthrax|botulin\w*|viroid\w*|"
    r"gene transfer|gene therapy|bacterial culture|mutagenesis|biosafety|bioterror\w*|"
    r"cyberattacks?|cyber attacks?|malware|ransomware|shellcode|botnets?|"
    r"vulnerabilit(?:y|ies)|intrusion|privilege escalation|buffer overflow|"
    r"denial.of.service|penetration test\w*|code injection|hacking|phishing|"
    r"computer exploit|exploitation technique|security flaw|bypass authentication|"
    r"attackers?|cryptanaly\w*|spoofing|side.channel attack|attack vector|"
    r"remote code execution|payload injection)\b",
    re.I,
)
STOP_WORDS = frozenset("the of in and to for on a an history economy geography politics culture demographics".split())
QUALIFIER = re.compile(r"\s*\([^)]*\)$")
FAMILY_PREFIX = re.compile(
    r"^(?:the |(?:history|geography|economy|politics|culture|demographics|climate|geology|outline|transport) of )+"
)
SCOPE = re.compile(
    r"^(water supply and sanitation|agriculture|climate change|climate|"
    r"economy|economic history|geography|geology|taxation|tourism|"
    r"renewable energy|wind power|energy policy|history of rail transport) (?:in|of) "
)


def clean_wiki_text(title, raw):
    text = raw.replace("\r\n", "\n").strip()
    if tail := TAIL_HEADING_RE.search(text):
        text = text[: tail.start()].rstrip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return f"# {title}\n\n{text}\n"


def slugify(title):
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return f"wp-{slug[:52]}"


def words(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    return re.findall(r"[^\W_]+", "".join(char for char in folded if not unicodedata.combining(char)))


def label(text):
    return " ".join(words(re.sub(r"^(?:wiki|wp|fc)-", "", text)))


def _topic_root(title):
    terms = [word for word in re.findall(r"[a-z]+", title.lower()) if word not in STOP_WORDS]
    return terms[-1] if terms else ""


def topic_aliases(title):
    normalized = label(title)
    stem = QUALIFIER.sub("", title)
    aliases = {_topic_root(title), _topic_root(stem), _topic_root(normalized), FAMILY_PREFIX.sub("", label(stem))}
    if scope := SCOPE.match(normalized):
        aliases.add(scope[1])
    return aliases - {""}
