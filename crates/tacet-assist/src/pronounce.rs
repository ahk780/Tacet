//! Saying words a voice model has no pronunciation for.
//!
//! One of the voice models (Kokoro) says English from a list of pronunciations, and leaves out
//! without a sound whatever is not on the list: most surnames, product names, and numbers
//! written in digits. So a sentence that holds such things is turned into sounds here first:
//! words on the list as the list has them, numbers written out, and other words by the
//! ordinary rules of English spelling. A name said by rule is not always said the way its owner
//! says it, but it is said.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};

/// A list of pronunciations, and rules for what is not on it.
pub struct Pronouncer {
    known: HashMap<String, String>,
}

/// One piece of a sentence.
#[derive(Debug, PartialEq)]
enum Piece {
    Word(String),
    Number(String),
    /// A sign that is said as a word, such as "%".
    Sign(&'static str),
    /// A mark that is kept as it is.
    Mark(char),
}

/// The marks the voice model understands.
const MARKS: &str = ";:,.!?—…\"()“”";

impl Pronouncer {
    /// Read a list in which each line holds a word and then its sounds, separated by spaces.
    pub fn load(lexicon: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(lexicon).with_context(|| format!("Could not read {}", lexicon.display()))?;
        let mut known = HashMap::with_capacity(200_000);
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let Some(word) = parts.next() else { continue };
            let sounds: String = parts.collect();
            if !sounds.is_empty() {
                known.entry(word.to_lowercase()).or_insert(sounds);
            }
        }
        Ok(Self { known })
    }

    #[cfg(test)]
    fn of(entries: &[(&str, &str)]) -> Self {
        Self { known: entries.iter().map(|(w, s)| (w.to_string(), s.replace(' ', ""))).collect() }
    }

    /// The sounds of a text, sentence by sentence, as code points: `None` when every word is
    /// on the list (the voice model then does as well by itself), or when the text is not in
    /// Latin letters.
    pub fn sounds(&self, text: &str) -> Option<Vec<Vec<i32>>> {
        let pieces = pieces(text)?;
        let needed = pieces.iter().any(|p| match p {
            Piece::Word(w) => !self.known.contains_key(&w.to_lowercase()),
            Piece::Number(_) | Piece::Sign(_) => true,
            Piece::Mark(_) => false,
        });
        if !needed {
            return None;
        }
        let mut sentences: Vec<String> = vec![String::new()];
        let mut quotes = 0;
        for piece in pieces {
            let sentence = sentences.last_mut().unwrap();
            let said = match piece {
                Piece::Mark(mark) => {
                    if mark == '"' {
                        quotes += 1;
                    }
                    if mark == '“' || mark == '(' || (mark == '"' && quotes % 2 == 1) {
                        // An opening mark stands directly before the word after it.
                        sentence.push(mark);
                        continue;
                    }
                    // Any other stands directly after the word before it.
                    let trimmed = sentence.trim_end().len();
                    sentence.truncate(trimmed);
                    sentence.push(mark);
                    sentence.push(' ');
                    if ".!?…".contains(mark) {
                        sentences.push(String::new());
                    }
                    continue;
                }
                Piece::Word(word) => self.word(&word),
                Piece::Number(number) => number_words(&number).split(' ').map(|w| self.word(w)).collect::<Vec<_>>().join(" "),
                Piece::Sign(name) => self.word(name),
            };
            if !said.is_empty() {
                sentence.push_str(&said);
                sentence.push(' ');
            }
        }
        let sentences: Vec<Vec<i32>> = sentences.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).map(|s| s.chars().map(|c| c as i32).collect()).collect();
        (!sentences.is_empty()).then_some(sentences)
    }

    /// The sounds of one word.
    fn word(&self, word: &str) -> String {
        let lower = word.to_lowercase();
        if let Some(sounds) = self.known.get(&lower) {
            return sounds.clone();
        }
        // "Okonkwo's": the name, and then the ending.
        if let Some(owner) = lower.strip_suffix("'s").filter(|o| !o.is_empty()) {
            let said = self.word(owner);
            let ending = match said.chars().last() {
                Some('s' | 'z' | 'ʃ' | 'ʒ' | 'ʧ' | 'ʤ') => "ɪz",
                Some('p' | 't' | 'k' | 'f' | 'θ') => "s",
                _ => "z",
            };
            return said + ending;
        }
        // "Anne-Marie", "rock'n'roll": part by part.
        if lower.contains(['-', '\'']) {
            return lower.split(['-', '\'']).filter(|p| !p.is_empty()).map(|p| self.word(p)).collect::<Vec<_>>().join(" ");
        }
        // "QA", "HTTP": letter by letter. (Longer words in capitals are more often shouted.)
        let letters = word.chars().count();
        if (2..=5).contains(&letters) && word.chars().all(|c| c.is_ascii_uppercase()) {
            return lower.chars().filter_map(|c| self.known.get(&c.to_string()).cloned()).collect::<Vec<_>>().join(" ");
        }
        by_rule(&lower)
    }
}

/// Take a text apart. `None` when it holds letters that are not Latin.
fn pieces(text: &str) -> Option<Vec<Piece>> {
    let mut plain = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\u{2019}' | '\u{2018}' | '`' => plain.push('\''),
            '\u{2013}' => plain.push('-'),
            c if c.is_ascii() => plain.push(c),
            c if MARKS.contains(c) => plain.push(c),
            c => match without_accent(c) {
                Some(base) => plain.push_str(base),
                None if c.is_alphabetic() => return None,
                None => plain.push(' '),
            },
        }
    }
    let c: Vec<char> = plain.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_ascii_alphabetic() {
            let start = i;
            while i < c.len() && (c[i].is_ascii_alphabetic() || ((c[i] == '\'' || c[i] == '-') && i + 1 < c.len() && c[i + 1].is_ascii_alphabetic() && i > start)) {
                i += 1;
            }
            out.push(Piece::Word(c[start..i].iter().collect()));
        } else if ch.is_ascii_digit() {
            let start = i;
            // Digits, with commas and points between digits, and an ending such as "rd".
            while i < c.len() && (c[i].is_ascii_digit() || ((c[i] == ',' || c[i] == '.') && i + 1 < c.len() && c[i + 1].is_ascii_digit())) {
                i += 1;
            }
            let rest: String = c[i..].iter().take(2).collect::<String>().to_lowercase();
            let ends_word = c.get(i + 2).is_none_or(|n| !n.is_ascii_alphabetic());
            if ["st", "nd", "rd", "th"].contains(&rest.as_str()) && ends_word {
                i += 2;
            }
            out.push(Piece::Number(c[start..i].iter().collect()));
            // "10:30" is said "ten thirty".
            if i + 1 < c.len() && c[i] == ':' && c[i + 1].is_ascii_digit() {
                i += 1;
            }
        } else {
            match ch {
                '%' => out.push(Piece::Sign("percent")),
                '&' => out.push(Piece::Sign("and")),
                '+' => out.push(Piece::Sign("plus")),
                '=' => out.push(Piece::Sign("equals")),
                '@' => out.push(Piece::Sign("at")),
                '$' => out.push(Piece::Sign("dollars")),
                '€' => out.push(Piece::Sign("euros")),
                '£' => out.push(Piece::Sign("pounds")),
                c if MARKS.contains(c) => out.push(Piece::Mark(c)),
                _ => {}
            }
            i += 1;
        }
    }
    Some(out)
}

/// A letter with an accent, as plain letters.
fn without_accent(c: char) -> Option<&'static str> {
    Some(match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => "a",
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'Ā' => "A",
        'æ' => "ae",
        'Æ' => "Ae",
        'ç' | 'ć' | 'č' => "c",
        'Ç' | 'Ć' | 'Č' => "C",
        'ď' | 'đ' | 'ð' => "d",
        'Đ' | 'Ď' => "D",
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ę' | 'ě' | 'ė' => "e",
        'È' | 'É' | 'Ê' | 'Ë' | 'Ē' => "E",
        'ğ' => "g",
        'ì' | 'í' | 'î' | 'ï' | 'ī' | 'ı' => "i",
        'Ì' | 'Í' | 'Î' | 'Ï' | 'İ' => "I",
        'ł' | 'ľ' => "l",
        'Ł' => "L",
        'ñ' | 'ń' | 'ň' => "n",
        'Ñ' => "N",
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ő' => "o",
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' => "O",
        'œ' => "oe",
        'ř' => "r",
        'ś' | 'š' => "s",
        'ş' => "sh",
        'Ś' | 'Š' | 'Ş' => "S",
        'ß' => "ss",
        'ť' | 'ţ' => "t",
        'þ' => "th",
        'ù' | 'ú' | 'û' | 'ü' | 'ū' | 'ů' | 'ű' => "u",
        'Ù' | 'Ú' | 'Û' | 'Ü' => "U",
        'ý' | 'ÿ' => "y",
        'ź' | 'ż' | 'ž' => "z",
        'Ź' | 'Ż' | 'Ž' => "Z",
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------
// Numbers
// ---------------------------------------------------------------------------------------

const ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

fn below_hundred(n: u64) -> String {
    match n {
        0..=19 => ONES[n as usize].to_string(),
        _ if n % 10 == 0 => TENS[(n / 10) as usize].to_string(),
        _ => format!("{} {}", TENS[(n / 10) as usize], ONES[(n % 10) as usize]),
    }
}

fn cardinal(n: u64) -> String {
    if n < 100 {
        return below_hundred(n);
    }
    let mut parts: Vec<String> = Vec::new();
    for (size, name) in [(1_000_000_000_000u64, "trillion"), (1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand"), (1, "")] {
        let group = n / size % 1000;
        if group == 0 {
            continue;
        }
        if group >= 100 {
            parts.push(format!("{} hundred", ONES[(group / 100) as usize]));
        }
        if group % 100 > 0 {
            parts.push(below_hundred(group % 100));
        }
        if !name.is_empty() {
            parts.push(name.to_string());
        }
    }
    parts.join(" ")
}

/// A number written in digits, in words: "214" is "two hundred fourteen", "3rd" is "third",
/// "2.5" is "two point five", and "1999" is "nineteen ninety nine".
pub fn number_words(written: &str) -> String {
    let lower = written.to_lowercase();
    let (digits, ordinal) = match ["st", "nd", "rd", "th"].iter().find(|e| lower.ends_with(**e)) {
        Some(ending) => (&lower[..lower.len() - ending.len()], true),
        None => (lower.as_str(), false),
    };
    // A comma groups thousands; a point divides.
    let grouped = digits.contains(',');
    let digits = digits.replace(',', "");
    let (whole, part) = digits.split_once('.').unwrap_or((&digits, ""));
    let digit_by_digit = |s: &str| s.chars().filter_map(|c| c.to_digit(10)).map(|d| ONES[d as usize]).collect::<Vec<_>>().join(" ");
    let mut said = match whole.parse::<u64>() {
        // A telephone number or the like: no one says "eight hundred quadrillion".
        Err(_) => digit_by_digit(whole),
        Ok(_) if whole.len() > 15 || (whole.len() > 1 && whole.starts_with('0')) => digit_by_digit(whole),
        // Years, and room numbers: in two halves.
        Ok(n) if whole.len() == 4 && !grouped && (1100..=2099).contains(&n) && !(2000..=2009).contains(&n) && part.is_empty() && !ordinal => {
            let (first, second) = (n / 100, n % 100);
            match second {
                0 => format!("{} hundred", below_hundred(first)),
                1..=9 => format!("{} oh {}", below_hundred(first), ONES[second as usize]),
                _ => format!("{} {}", below_hundred(first), below_hundred(second)),
            }
        }
        Ok(n) => cardinal(n),
    };
    if !part.is_empty() {
        said = format!("{said} point {}", digit_by_digit(part));
    } else if ordinal {
        let (before, last) = said.rsplit_once(' ').map_or(("", said.as_str()), |(b, l)| (b, l));
        let last = match last {
            "one" => "first".to_string(),
            "two" => "second".to_string(),
            "three" => "third".to_string(),
            "five" => "fifth".to_string(),
            "eight" => "eighth".to_string(),
            "nine" => "ninth".to_string(),
            "twelve" => "twelfth".to_string(),
            tens if tens.ends_with('y') => format!("{}ieth", &tens[..tens.len() - 1]),
            other => format!("{other}th"),
        };
        said = if before.is_empty() { last } else { format!("{before} {last}") };
    }
    said
}

// ---------------------------------------------------------------------------------------
// Numbers in a sentence, in several languages
// ---------------------------------------------------------------------------------------

/// Write the numbers of a sentence the way they are said, for a voice to read.
///
/// The voice models read short numbers well and long ones badly: "room 214" has come out as
/// "room 2 number 10" (measured by transcribing what they say), in every language tried. So
/// numbers are written out in words where Tacet knows the words (English, Spanish, French,
/// German, Portuguese, Italian and Dutch), and elsewhere long numbers are given digit by
/// digit, which is plain but never wrong.
pub fn spell_numbers(text: &str, language: &str) -> String {
    let words: Option<fn(u64) -> String> = match language {
        "en" => Some(cardinal),
        "es" => Some(spanish),
        "fr" => Some(french),
        "de" => Some(german),
        "pt" => Some(portuguese),
        "it" => Some(italian),
        "nl" => Some(dutch),
        _ => None,
    };
    let english = language == "en";
    // Between digits, one of these groups thousands and the other divides.
    let (grouping, dividing) = if english { (',', '.') } else { ('.', ',') };
    let point = match language {
        "en" => "point",
        "es" => "coma",
        "fr" => "virgule",
        "de" => "Komma",
        "pt" => "vírgula",
        "it" => "virgola",
        "nl" => "komma",
        _ => "",
    };
    let c: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0;
    while i < c.len() {
        if !c[i].is_ascii_digit() {
            out.push(c[i]);
            i += 1;
            continue;
        }
        // Part of a word such as "A4" or "v2": left as it is.
        let in_word = i > 0 && c[i - 1].is_alphabetic();
        let start = i;
        while i < c.len() && c[i].is_ascii_digit() {
            i += 1;
        }
        let digits_at = |from: usize| c[from..].iter().take_while(|d| d.is_ascii_digit()).count();
        let mut whole: String = c[start..i].iter().collect();
        // "1,250" (or "1.250", or "1 250" in French): thousands in groups of three.
        let groups_thousands = |ch: char| ch == grouping || (language == "fr" && matches!(ch, ' ' | '\u{a0}' | '\u{202f}'));
        if whole.len() <= 3 && whole != "0" {
            while i + 3 < c.len() && groups_thousands(c[i]) && digits_at(i + 1) == 3 {
                whole.extend(&c[i + 1..i + 4]);
                i += 4;
            }
        }
        let mut part = String::new();
        if i + 1 < c.len() && c[i] == dividing && c[i + 1].is_ascii_digit() {
            let n = digits_at(i + 1);
            part = c[i + 1..i + 1 + n].iter().collect();
            i += 1 + n;
        }
        let written: String = c[start..i].iter().collect();
        if in_word {
            out.push_str(&written);
            continue;
        }
        if english {
            // With an ending such as "rd", and years in two halves.
            let ending: String = c[i..].iter().take(2).collect::<String>().to_lowercase();
            let ends_word = c.get(i + 2).is_none_or(|n| !n.is_alphabetic());
            let ordinal = part.is_empty() && ["st", "nd", "rd", "th"].contains(&ending.as_str()) && ends_word;
            if ordinal {
                i += 2;
            }
            // "10:30" is said "ten thirty".
            let clock = i + 1 < c.len() && c[i] == ':' && c[i + 1].is_ascii_digit();
            let plain = c[start..i].iter().filter(|ch| **ch != ',').collect::<String>();
            out.push_str(&number_words(&if written.contains(',') { c[start..i].iter().collect() } else { plain }));
            if clock {
                out.push(' ');
                i += 1;
            }
            continue;
        }
        let long = whole.len() >= 3;
        let value = whole.parse::<u64>().ok().filter(|_| whole.len() <= 12 && !(whole.len() > 1 && whole.starts_with('0')));
        let digit_by_digit = |digits: &str| digits.chars().map(String::from).collect::<Vec<_>>().join(" ");
        match (words, value) {
            // Short whole numbers are read well as they are, and agree with their noun that way.
            _ if !long && (part.is_empty() || words.is_none()) => out.push_str(&written),
            (Some(words), Some(value)) => {
                out.push_str(&words(value));
                if !part.is_empty() {
                    out.push_str(&format!(" {point} {}", part.chars().filter_map(|d| d.to_digit(10)).map(|d| words(d as u64)).collect::<Vec<_>>().join(" ")));
                }
            }
            _ => {
                out.push_str(&digit_by_digit(&whole));
                if !part.is_empty() {
                    out.push(dividing);
                    out.push(' ');
                    out.push_str(&digit_by_digit(&part));
                }
            }
        }
    }
    out
}

/// A number in groups of three digits, largest first: (millions, thousands, the rest).
fn groups(n: u64) -> (u64, u64, u64) {
    (n / 1_000_000, n / 1_000 % 1_000, n % 1_000)
}

fn spanish(n: u64) -> String {
    const UNITS: [&str; 30] = [
        "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce", "trece", "catorce", "quince",
        "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco",
        "veintiséis", "veintisiete", "veintiocho", "veintinueve",
    ];
    const TENS: [&str; 10] = ["", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"];
    const HUNDREDS: [&str; 10] = ["", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos", "ochocientos", "novecientos"];
    fn below_thousand(n: u64) -> String {
        if n == 100 {
            return "cien".to_string();
        }
        let mut parts: Vec<String> = Vec::new();
        if n >= 100 {
            parts.push(HUNDREDS[(n / 100) as usize].to_string());
        }
        match n % 100 {
            0 => {}
            r @ 1..=29 => parts.push(UNITS[r as usize].to_string()),
            r if r % 10 == 0 => parts.push(TENS[(r / 10) as usize].to_string()),
            r => parts.push(format!("{} y {}", TENS[(r / 10) as usize], UNITS[(r % 10) as usize])),
        }
        parts.join(" ")
    }
    // "uno" is "un" before "mil" and "millones".
    let short = |words: String| match words.strip_suffix("veintiuno") {
        Some(before) => format!("{before}veintiún"),
        None => words.strip_suffix("uno").map(|before| format!("{before}un")).unwrap_or(words),
    };
    if n == 0 {
        return UNITS[0].to_string();
    }
    let (millions, thousands, rest) = groups(n);
    let mut parts: Vec<String> = Vec::new();
    match millions {
        0 => {}
        1 => parts.push("un millón".to_string()),
        m => parts.push(format!("{} millones", short(spanish(m)))),
    }
    match thousands {
        0 => {}
        1 => parts.push("mil".to_string()),
        t => parts.push(format!("{} mil", short(below_thousand(t)))),
    }
    if rest > 0 {
        parts.push(below_thousand(rest));
    }
    parts.join(" ")
}

fn french(n: u64) -> String {
    const UNITS: [&str; 20] = [
        "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize",
        "dix-sept", "dix-huit", "dix-neuf",
    ];
    const TENS: [&str; 7] = ["", "", "vingt", "trente", "quarante", "cinquante", "soixante"];
    fn below_hundred(n: u64) -> String {
        match n {
            0..=19 => UNITS[n as usize].to_string(),
            20..=69 => match n % 10 {
                0 => TENS[(n / 10) as usize].to_string(),
                1 => format!("{} et un", TENS[(n / 10) as usize]),
                u => format!("{}-{}", TENS[(n / 10) as usize], UNITS[u as usize]),
            },
            71 => "soixante et onze".to_string(),
            70..=79 => format!("soixante-{}", UNITS[(n - 60) as usize]),
            80 => "quatre-vingts".to_string(),
            _ => format!("quatre-vingt-{}", UNITS[(n - 80) as usize]),
        }
    }
    fn below_thousand(n: u64) -> String {
        let mut parts: Vec<String> = Vec::new();
        match n / 100 {
            0 => {}
            1 => parts.push("cent".to_string()),
            h => parts.push(format!("{} cent{}", UNITS[h as usize], if n % 100 == 0 { "s" } else { "" })),
        }
        if n % 100 > 0 {
            parts.push(below_hundred(n % 100));
        }
        parts.join(" ")
    }
    if n == 0 {
        return UNITS[0].to_string();
    }
    let (millions, thousands, rest) = groups(n);
    let mut parts: Vec<String> = Vec::new();
    match millions {
        0 => {}
        1 => parts.push("un million".to_string()),
        m => parts.push(format!("{} millions", french(m))),
    }
    match thousands {
        0 => {}
        1 => parts.push("mille".to_string()),
        // No plural "s" before "mille".
        t => parts.push(format!("{} mille", below_thousand(t).trim_end_matches('s'))),
    }
    if rest > 0 {
        parts.push(below_thousand(rest));
    }
    parts.join(" ")
}

fn german(n: u64) -> String {
    const UNITS: [&str; 20] = [
        "null", "ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn",
        "sechzehn", "siebzehn", "achtzehn", "neunzehn",
    ];
    const TENS: [&str; 10] = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"];
    // `alone`: nothing follows, so that 1 is "eins".
    fn below_hundred(n: u64, alone: bool) -> String {
        match n {
            1 if alone => "eins".to_string(),
            0..=19 => UNITS[n as usize].to_string(),
            _ if n % 10 == 0 => TENS[(n / 10) as usize].to_string(),
            _ => format!("{}und{}", UNITS[(n % 10) as usize], TENS[(n / 10) as usize]),
        }
    }
    fn below_thousand(n: u64, alone: bool) -> String {
        let mut parts: Vec<String> = Vec::new();
        if n >= 100 {
            parts.push(format!("{}hundert", UNITS[(n / 100) as usize]));
        }
        if n % 100 > 0 {
            parts.push(below_hundred(n % 100, alone));
        }
        parts.join(" ")
    }
    if n == 0 {
        return UNITS[0].to_string();
    }
    let (millions, thousands, rest) = groups(n);
    let mut parts: Vec<String> = Vec::new();
    match millions {
        0 => {}
        1 => parts.push("eine Million".to_string()),
        m => parts.push(format!("{} Millionen", german(m))),
    }
    if thousands > 0 {
        parts.push(format!("{}tausend", below_thousand(thousands, false).replace(' ', "")));
    }
    if rest > 0 {
        parts.push(below_thousand(rest, true));
    }
    parts.join(" ")
}

fn portuguese(n: u64) -> String {
    const UNITS: [&str; 20] = [
        "zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze", "treze", "catorze", "quinze", "dezesseis",
        "dezessete", "dezoito", "dezenove",
    ];
    const TENS: [&str; 10] = ["", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa"];
    const HUNDREDS: [&str; 10] = ["", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos", "oitocentos", "novecentos"];
    fn below_thousand(n: u64) -> String {
        if n == 100 {
            return "cem".to_string();
        }
        let mut parts: Vec<String> = Vec::new();
        if n >= 100 {
            parts.push(HUNDREDS[(n / 100) as usize].to_string());
        }
        match n % 100 {
            0 => {}
            r @ 1..=19 => parts.push(UNITS[r as usize].to_string()),
            r if r % 10 == 0 => parts.push(TENS[(r / 10) as usize].to_string()),
            r => parts.push(format!("{} e {}", TENS[(r / 10) as usize], UNITS[(r % 10) as usize])),
        }
        parts.join(" e ")
    }
    if n == 0 {
        return UNITS[0].to_string();
    }
    let (millions, thousands, rest) = groups(n);
    let mut said = String::new();
    match millions {
        0 => {}
        1 => said.push_str("um milhão"),
        m => said.push_str(&format!("{} milhões", portuguese(m))),
    }
    match thousands {
        0 => {}
        t => {
            if !said.is_empty() {
                said.push(' ');
            }
            said.push_str(&if t == 1 { "mil".to_string() } else { format!("{} mil", below_thousand(t)) });
        }
    }
    if rest > 0 {
        // "e" stands before a last part that is below a hundred or a round hundred.
        if !said.is_empty() {
            said.push_str(if rest < 100 || rest % 100 == 0 { " e " } else { " " });
        }
        said.push_str(&below_thousand(rest));
    }
    said
}

fn italian(n: u64) -> String {
    const UNITS: [&str; 20] = [
        "zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove", "dieci", "undici", "dodici", "tredici", "quattordici", "quindici",
        "sedici", "diciassette", "diciotto", "diciannove",
    ];
    const TENS: [&str; 10] = ["", "", "venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta", "novanta"];
    fn below_hundred(n: u64) -> String {
        match n {
            0..=19 => UNITS[n as usize].to_string(),
            _ => {
                let (tens, unit) = (TENS[(n / 10) as usize], n % 10);
                match unit {
                    0 => tens.to_string(),
                    // The tens lose their last letter before "uno" and "otto".
                    1 | 8 => format!("{}{}", &tens[..tens.len() - 1], UNITS[unit as usize]),
                    3 => format!("{tens}tré"),
                    _ => format!("{tens}{}", UNITS[unit as usize]),
                }
            }
        }
    }
    fn below_thousand(n: u64) -> String {
        let mut parts: Vec<String> = Vec::new();
        match n / 100 {
            0 => {}
            1 => parts.push("cento".to_string()),
            h => parts.push(format!("{}cento", UNITS[h as usize])),
        }
        if n % 100 > 0 {
            parts.push(below_hundred(n % 100));
        }
        parts.join(" ")
    }
    if n == 0 {
        return UNITS[0].to_string();
    }
    let (millions, thousands, rest) = groups(n);
    let mut parts: Vec<String> = Vec::new();
    match millions {
        0 => {}
        1 => parts.push("un milione".to_string()),
        m => parts.push(format!("{} milioni", italian(m))),
    }
    match thousands {
        0 => {}
        1 => parts.push("mille".to_string()),
        t => parts.push(format!("{}mila", below_thousand(t).replace(' ', ""))),
    }
    if rest > 0 {
        parts.push(below_thousand(rest));
    }
    parts.join(" ")
}

fn dutch(n: u64) -> String {
    const UNITS: [&str; 20] = [
        "nul", "een", "twee", "drie", "vier", "vijf", "zes", "zeven", "acht", "negen", "tien", "elf", "twaalf", "dertien", "veertien", "vijftien",
        "zestien", "zeventien", "achttien", "negentien",
    ];
    const TENS: [&str; 10] = ["", "", "twintig", "dertig", "veertig", "vijftig", "zestig", "zeventig", "tachtig", "negentig"];
    fn below_hundred(n: u64) -> String {
        match n {
            0..=19 => UNITS[n as usize].to_string(),
            _ if n % 10 == 0 => TENS[(n / 10) as usize].to_string(),
            // After "twee" and "drie" the "en" is written "ën".
            _ => format!("{}{}{}", UNITS[(n % 10) as usize], if matches!(n % 10, 2 | 3) { "ën" } else { "en" }, TENS[(n / 10) as usize]),
        }
    }
    fn below_thousand(n: u64) -> String {
        let mut parts: Vec<String> = Vec::new();
        match n / 100 {
            0 => {}
            1 => parts.push("honderd".to_string()),
            h => parts.push(format!("{}honderd", UNITS[h as usize])),
        }
        if n % 100 > 0 {
            parts.push(below_hundred(n % 100));
        }
        parts.join(" ")
    }
    if n == 0 {
        return UNITS[0].to_string();
    }
    let (millions, thousands, rest) = groups(n);
    let mut parts: Vec<String> = Vec::new();
    if millions > 0 {
        parts.push(format!("{} miljoen", dutch(millions)));
    }
    match thousands {
        0 => {}
        1 => parts.push("duizend".to_string()),
        t => parts.push(format!("{}duizend", below_thousand(t).replace(' ', ""))),
    }
    if rest > 0 {
        parts.push(below_thousand(rest));
    }
    parts.join(" ")
}

// ---------------------------------------------------------------------------------------
// Words by rule
// ---------------------------------------------------------------------------------------

/// The sounds of a word nobody has listed, by the ordinary rules of English spelling.
/// `word` is in lower case and plain letters.
pub fn by_rule(word: &str) -> String {
    let c: Vec<char> = word.chars().filter(|c| c.is_ascii_lowercase()).collect();
    let is_vowel = |ch: char| "aeiou".contains(ch);
    let at = |i: usize| c.get(i).copied().unwrap_or(' ');
    // (sound, whether it is a vowel)
    let mut sounds: Vec<(&'static str, bool)> = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let (a, b, d) = (c[i], at(i + 1), at(i + 2));
        let before = if i == 0 { ' ' } else { c[i - 1] };
        let last = i + 1 == c.len();
        let two_last = i + 2 == c.len();
        let (sound, used, vowel): (&'static str, usize, bool) = match (a, b, d) {
            // ---- consonants written with more than one letter
            ('k', 'n', _) | ('g', 'n', _) | ('p', 'n', _) if i == 0 => ("n", 2, false),
            ('w', 'r', _) if i == 0 => ("ɹ", 2, false),
            ('p', 's', _) if i == 0 => ("s", 2, false),
            ('x', _, _) if i == 0 => ("z", 1, false),
            ('t', 'c', 'h') => ("ʧ", 3, false),
            ('s', 'c', 'h') => ("sk", 3, false),
            ('s', 'h', _) => ("ʃ", 2, false),
            ('c', 'h', _) => ("ʧ", 2, false),
            ('t', 'h', _) => ("θ", 2, false),
            ('p', 'h', _) => ("f", 2, false),
            ('c', 'k', _) => ("k", 2, false),
            ('q', 'u', _) => ("kw", 2, false),
            ('w', 'h', _) => ("w", 2, false),
            ('g', 'h', _) if i == 0 => ("ɡ", 2, false),
            ('g', 'h', _) => ("", 2, false),
            ('d', 'g', 'e' | 'i' | 'y') => ("ʤ", 2, false),
            ('n', 'g', _) if two_last || !is_vowel(d) => ("ŋ", 2, false),
            ('n', 'k', _) => ("ŋk", 2, false),
            // ---- a letter written twice is said once
            (x, y, _) if x == y && !is_vowel(x) && x != 'y' => ("", 1, false),
            // ---- single consonants
            ('c', 'e' | 'i' | 'y', _) => ("s", 1, false),
            ('c', _, _) | ('k', _, _) | ('q', _, _) => ("k", 1, false),
            ('g', 'e' | 'i' | 'y', _) => ("ʤ", 1, false),
            ('g', _, _) => ("ɡ", 1, false),
            ('j', _, _) => ("ʤ", 1, false),
            ('x', _, _) => ("ks", 1, false),
            ('r', _, _) => ("ɹ", 1, false),
            ('h', _, _) if last && is_vowel(before) => ("", 1, false),
            ('y', v, _) if is_vowel(v) && (i == 0 || is_vowel(before)) => ("j", 1, false),
            ('b', _, _) => ("b", 1, false),
            ('d', _, _) => ("d", 1, false),
            ('f', _, _) => ("f", 1, false),
            ('h', _, _) => ("h", 1, false),
            ('l', _, _) => ("l", 1, false),
            ('m', _, _) => ("m", 1, false),
            ('n', _, _) => ("n", 1, false),
            ('p', _, _) => ("p", 1, false),
            ('s', _, _) => ("s", 1, false),
            ('t', _, _) => ("t", 1, false),
            ('v', _, _) => ("v", 1, false),
            ('w', _, _) => ("w", 1, false),
            ('z', _, _) => ("z", 1, false),
            // ---- vowels written with two letters
            ('e', 'e', _) | ('e', 'a', _) | ('i', 'e', _) => ("i", 2, true),
            ('o', 'o', _) | ('u', 'e', _) => ("u", 2, true),
            ('o', 'u', _) => ("W", 2, true),
            ('o', 'w', _) if two_last => ("O", 2, true),
            ('o', 'w', _) if !is_vowel(d) => ("W", 2, true),
            ('o', 'a', _) => ("O", 2, true),
            ('o', 'i', _) | ('o', 'y', _) => ("Y", 2, true),
            ('a', 'i', _) | ('a', 'y', _) | ('e', 'i', _) | ('e', 'y', _) => ("A", 2, true),
            ('a', 'u', _) => ("ɔ", 2, true),
            ('a', 'w', _) if !is_vowel(d) => ("ɔ", 2, true),
            ('e', 'u', _) => ("ju", 2, true),
            ('e', 'w', _) if !is_vowel(d) => ("ju", 2, true),
            // ---- a vowel before "r" and no further vowel
            ('a', 'r', n) if !is_vowel(n) => ("ɑ", 1, true),
            ('o', 'r', n) if !is_vowel(n) => ("ɔ", 1, true),
            ('e', 'r', n) if !is_vowel(n) => ("ə", 1, true),
            ('i', 'r', n) | ('u', 'r', n) if !is_vowel(n) => ("ɜ", 1, true),
            // ---- a vowel, a consonant, and a silent "e" at the end: the vowel is long
            (v, k, 'e') if i + 3 == c.len() && is_vowel(v) && !is_vowel(k) && k != 'x' && k != ' ' => (
                match v {
                    'a' => "A",
                    'e' => "i",
                    'i' => "I",
                    'o' => "O",
                    _ => "u",
                },
                1,
                true,
            ),
            // ---- at the end of the word
            ('a', _, _) if last => ("ə", 1, true),
            ('e', _, _) if last => (if sounds.iter().any(|s| s.1) { "" } else { "i" }, 1, true),
            ('i', _, _) | ('y', _, _) if last => ("i", 1, true),
            ('o', _, _) if last => ("O", 1, true),
            ('u', _, _) if last => ("u", 1, true),
            // ---- "o" and "u" before one consonant and a vowel are long
            ('o', k, v) if !is_vowel(k) && is_vowel(v) => ("O", 1, true),
            ('u', k, v) if !is_vowel(k) && is_vowel(v) => ("u", 1, true),
            // ---- otherwise short
            ('a', _, _) => ("æ", 1, true),
            ('e', _, _) => ("ɛ", 1, true),
            ('i', _, _) | ('y', _, _) => ("ɪ", 1, true),
            ('o', _, _) => ("ɑ", 1, true),
            ('u', _, _) => ("ʌ", 1, true),
            _ => ("", 1, false),
        };
        if !sound.is_empty() {
            sounds.push((sound, vowel));
        }
        i += used;
    }
    // The weight falls on the syllable before the last; in short words on the first.
    let vowels: Vec<usize> = sounds.iter().enumerate().filter(|(_, s)| s.1).map(|(i, _)| i).collect();
    let stressed = match vowels.len() {
        0 => None,
        1 | 2 => Some(vowels[0]),
        n => Some(vowels[n - 2]),
    };
    // In a long word, a short "e" in a last syllable without weight is hardly said: "Sorensen".
    if let (Some(&final_vowel), Some(stressed)) = (vowels.last(), stressed) {
        if vowels.len() >= 3 && final_vowel != stressed && sounds[final_vowel].0 == "ɛ" && final_vowel + 1 < sounds.len() {
            sounds[final_vowel].0 = "ə";
        }
    }
    let mut out = String::new();
    for (i, (sound, _)) in sounds.iter().enumerate() {
        if Some(i) == stressed {
            out.push('ˈ');
        }
        out.push_str(sound);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_written_out() {
        for (digits, words) in [
            ("0", "zero"),
            ("7", "seven"),
            ("10", "ten"),
            ("21", "twenty one"),
            ("214", "two hundred fourteen"),
            ("1,200", "one thousand two hundred"),
            ("3000", "three thousand"),
            ("1999", "nineteen ninety nine"),
            ("2026", "twenty twenty six"),
            ("2005", "two thousand five"),
            ("1905", "nineteen oh five"),
            ("1,000,001", "one million one"),
            ("3rd", "third"),
            ("1st", "first"),
            ("22nd", "twenty second"),
            ("30th", "thirtieth"),
            ("11th", "eleventh"),
            ("2.5", "two point five"),
            ("0.25", "zero point two five"),
            ("007", "zero zero seven"),
        ] {
            assert_eq!(number_words(digits), words, "{digits}");
        }
    }

    #[test]
    fn numbers_in_a_sentence_are_written_the_way_they_are_said() {
        for (language, written, said) in [
            ("en", "Room 214, at 10:30 on May 3rd.", "Room two hundred fourteen, at ten thirty on May third."),
            ("en", "We sold 1,250 units in 2026, 12.5% more.", "We sold one thousand two hundred fifty units in twenty twenty six, twelve point five% more."),
            ("en", "Print it on A4 with v2.", "Print it on A4 with v2."),
            ("es", "La sala 214 tiene 21 sillas.", "La sala doscientos catorce tiene 21 sillas."),
            ("es", "Son 1.250 en 2026 y 21.000 después; 100 o 101.", "Son mil doscientos cincuenta en dos mil veintiséis y veintiún mil después; cien o ciento uno."),
            ("es", "Sube 12,5 y 1.000.000.", "Sube doce coma cinco y un millón."),
            ("fr", "La salle 214, puis 1 250 en 2026.", "La salle deux cent quatorze, puis mille deux cent cinquante en deux mille vingt-six."),
            ("fr", "180, 171, 199, 200, 80 000.", "cent quatre-vingts, cent soixante et onze, cent quatre-vingt-dix-neuf, deux cents, quatre-vingt mille."),
            ("de", "Raum 214, dann 1.250 im Jahr 2026.", "Raum zweihundert vierzehn, dann eintausend zweihundert fünfzig im Jahr zweitausend sechsundzwanzig."),
            ("de", "101 und 21.000 und 1.000.000.", "einhundert eins und einundzwanzigtausend und eine Million."),
            ("pt", "A sala 214, depois 1.250 em 2026 e 1.200.", "A sala duzentos e catorze, depois mil duzentos e cinquenta em dois mil e vinte e seis e mil e duzentos."),
            ("it", "La sala 214, poi 1.250 nel 2026 e 128.", "La sala duecento quattordici, poi mille duecento cinquanta nel duemila ventisei e cento ventotto."),
            ("nl", "Zaal 214, dan 1.250 in 2026 en 122.", "Zaal tweehonderd veertien, dan duizend tweehonderd vijftig in tweeduizend zesentwintig en honderd tweeëntwintig."),
            ("de", "Es sind 3,75 Meter und 250,5 Liter.", "Es sind drei Komma sieben fünf Meter und zweihundert fünfzig Komma fünf Liter."),
            // Where Tacet does not know the words: long numbers digit by digit, short ones as they are.
            ("pl", "Sala 214 o 10, w 1250.", "Sala 2 1 4 o 10, w 1 2 5 0."),
            ("sv", "Rum 21 och 12,5.", "Rum 21 och 12,5."),
        ] {
            assert_eq!(spell_numbers(written, language), said, "{language}: {written}");
        }
    }

    #[test]
    fn unlisted_words_are_said_by_rule() {
        for (word, sounds) in [
            ("okonkwo", "OkˈɑŋkwO"),
            ("quorvex", "kwˈɔɹvɛks"),
            ("sorensen", "sOɹˈɛnsən"),
            ("annika", "ænˈɪkə"),
            ("priya", "pɹˈɪjə"),
            ("tasset", "tˈæsɛt"),
            ("knightly", "nˈɪtli"),
            ("zhang", "zhˈæŋ"),
            ("mike", "mˈIk"),
            ("shaw", "ʃˈɔ"),
            ("be", "bˈi"),
        ] {
            assert_eq!(by_rule(word), sounds, "{word}");
        }
    }

    #[test]
    fn a_sentence_becomes_sounds_only_when_it_must() {
        let list = Pronouncer::of(&[
            ("mister", "m ˈ ɪ s t ə ɹ"),
            ("will", "w ɪ l"),
            ("show", "ʃ ˈ O"),
            ("it", "ɪ t"),
            ("at", "æ t"),
            ("ten", "t ˈ ɛ n"),
            ("thirty", "θ ˈ ɜ ɹ t i"),
            ("percent", "p ə ɹ s ˈ ɛ n t"),
            ("q", "k j ˈ u"),
            ("a", "ˈ A"),
            ("co-op", "k ˈ O ˌ ɑ p"),
            ("the", "ð ə"),
        ]);
        let said = |text: &str| list.sounds(text).map(|s| s.iter().map(|s| s.iter().map(|c| char::from_u32(*c as u32).unwrap()).collect::<String>()).collect::<Vec<_>>());
        // Every word is listed: the voice model is left to do it.
        assert_eq!(said("Mister will show it."), None);
        assert_eq!(said("Will the co-op show it?"), None);
        // A name that is not: the whole sentence, with marks where they were.
        assert_eq!(said("Mister Okonkwo will show it."), Some(vec!["mˈɪstəɹ OkˈɑŋkwO wɪl ʃˈO ɪt.".to_string()]));
        // Numbers and signs are said; each sentence is given by itself.
        assert_eq!(said("Show it at 10:30. It will show 30%!"), Some(vec!["ʃˈO ɪt æt tˈɛn θˈɜɹti.".to_string(), "ɪt wɪl ʃˈO θˈɜɹti pəɹsˈɛnt!".to_string()]));
        // Endings, letters said one by one, accents, and quotes.
        assert_eq!(said("Okonkwo's QA, “Søren”"), Some(vec!["OkˈɑŋkwOz kjˈu ˈA, “sˈOɹɛn”".to_string()]));
        // Other scripts are not for these rules.
        assert_eq!(said("会议 at ten"), None);
        assert_eq!(said(""), None);
    }
}
