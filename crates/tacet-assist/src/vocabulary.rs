//! Names and special words the user wants spelled right.
//!
//! A speech model writes what it hears with the words it knows: "Kubernetes" comes out as
//! "Cooper Netties", a colleague's name as something ordinary. Given the right spellings,
//! Tacet puts them back wherever a transcript holds something that sounds the same.
//!
//! This is done after recognition, on the words, so it works the same with every model. It is
//! deliberately careful: ordinary words are left alone, short terms are only matched exactly,
//! and nothing is joined across a comma or a full stop. It is made for languages written with
//! spaces between words, and its idea of what sounds alike is English.

use std::collections::HashSet;
use std::sync::OnceLock;

use crate::transcribe::{Recognition, Word};

/// The most terms that are looked for, and the longest a term may be.
const MAX_TERMS: usize = 500;
const MAX_TERM_CHARS: usize = 60;
const MAX_TERM_WORDS: usize = 4;

/// The right spellings, ready for comparing.
#[derive(Debug, Default)]
pub struct Vocabulary {
    terms: Vec<Term>,
}

#[derive(Debug)]
struct Term {
    /// As the user wrote it.
    text: String,
    /// Its letters and digits only, in lower case.
    key: String,
    /// Roughly how it sounds.
    sound: Vec<char>,
    words: usize,
}

impl Vocabulary {
    /// From what the user typed: one term each, such as "Kubernetes" or "Priya Raman".
    pub fn new(terms: &[String]) -> Self {
        let mut seen = HashSet::new();
        let terms = terms
            .iter()
            .map(|t| crate::transcribe::tidy(t))
            .filter(|t| t.chars().count() <= MAX_TERM_CHARS)
            .filter_map(|text| {
                let key = letters(&text);
                let words = text.split(' ').filter(|w| !letters(w).is_empty()).count();
                (!key.is_empty() && words <= MAX_TERM_WORDS && seen.insert(key.clone())).then(|| Term { sound: sound(&key), key, words, text })
            })
            .take(MAX_TERMS)
            .collect();
        Self { terms }
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Put the right spellings into a piece of text.
    pub fn correct(&self, text: &str) -> String {
        if self.terms.is_empty() {
            return text.to_string();
        }
        let pieces: Vec<&str> = text.split(' ').collect();
        let mut out: Vec<String> = Vec::with_capacity(pieces.len());
        let mut at = 0;
        for change in self.changes(&pieces) {
            out.extend(pieces[at..change.from].iter().map(|p| p.to_string()));
            out.push(change.written);
            at = change.to;
        }
        out.extend(pieces[at..].iter().map(|p| p.to_string()));
        out.join(" ")
    }

    /// Put the right spellings into what was recognised: its text, and its words with their times.
    pub fn apply(&self, recognition: &mut Recognition) {
        if self.terms.is_empty() {
            return;
        }
        recognition.text = self.correct(&recognition.text);
        let pieces: Vec<&str> = recognition.words.iter().map(|w| w.text.as_str()).collect();
        let changes = self.changes(&pieces);
        if changes.is_empty() {
            return;
        }
        let mut words: Vec<Word> = Vec::with_capacity(recognition.words.len());
        let mut at = 0;
        for change in changes {
            words.extend_from_slice(&recognition.words[at..change.from]);
            words.push(Word { text: change.written, start: recognition.words[change.from].start, end: recognition.words[change.to - 1].end });
            at = change.to;
        }
        words.extend_from_slice(&recognition.words[at..]);
        recognition.words = words;
    }

    /// What to change in a run of words: which words (`from..to`) become what.
    fn changes(&self, pieces: &[&str]) -> Vec<Change> {
        let parts: Vec<Part> = pieces.iter().map(|p| Part::of(p)).collect();
        let mut found: Vec<(f32, Change)> = Vec::new();
        for from in 0..parts.len() {
            if parts[from].key.is_empty() {
                continue;
            }
            for term in &self.terms {
                // A term the model did not know is often written as more words than it has.
                for count in term.words.saturating_sub(1).max(1)..=term.words + 2 {
                    let to = from + count;
                    if to > parts.len() {
                        break;
                    }
                    let window = &parts[from..to];
                    // Never across the end of a clause, and never over something without letters.
                    if window[..count - 1].iter().any(|p| p.ends_clause) || window.iter().any(|p| p.key.is_empty()) {
                        break;
                    }
                    let key: String = window.iter().map(|p| p.key.as_str()).collect();
                    let likeness = if key == term.key {
                        1.0
                    } else if window.iter().all(|p| is_ordinary(&p.key)) {
                        0.0
                    } else {
                        sounds_alike(&sound(&key), &term.sound)
                    };
                    if likeness == 0.0 {
                        continue;
                    }
                    let written = format!("{}{}{}", window[0].before, term.text, window[count - 1].after);
                    if written == pieces[from..to].join(" ") {
                        // Already right: keep it, and keep anything else from claiming these words.
                        found.push((2.0, Change { from, to, written }));
                    } else {
                        found.push((likeness, Change { from, to, written }));
                    }
                }
            }
        }
        // The surest first; of equally sure ones, the one that takes more words.
        found.sort_by(|a, b| b.0.total_cmp(&a.0).then((b.1.to - b.1.from).cmp(&(a.1.to - a.1.from))).then(a.1.from.cmp(&b.1.from)));
        let mut taken = vec![false; parts.len()];
        let mut changes: Vec<Change> = Vec::new();
        for (likeness, change) in found {
            if taken[change.from..change.to].iter().any(|t| *t) {
                continue;
            }
            taken[change.from..change.to].iter_mut().for_each(|t| *t = true);
            if likeness <= 1.0 {
                changes.push(change);
            }
        }
        changes.sort_by_key(|c| c.from);
        changes
    }
}

struct Change {
    from: usize,
    to: usize,
    written: String,
}

/// One written word taken apart: what stands before its letters, its letters, what stands after.
struct Part<'a> {
    before: &'a str,
    key: String,
    after: &'a str,
    /// A comma, full stop or the like follows: what comes next belongs to something else.
    ends_clause: bool,
}

impl<'a> Part<'a> {
    fn of(piece: &'a str) -> Self {
        let first = piece.char_indices().find(|(_, c)| c.is_alphanumeric()).map(|(i, _)| i);
        let Some(first) = first else { return Part { before: piece, key: String::new(), after: "", ends_clause: true } };
        let last = piece.char_indices().rev().find(|(_, c)| c.is_alphanumeric()).map(|(i, c)| i + c.len_utf8()).unwrap_or(piece.len());
        let mut core_end = last;
        // "Priya's": the 's stays where it is.
        let core = &piece[first..last];
        for ending in ["'s", "\u{2019}s"] {
            if core.len() > ending.len() && core.to_lowercase().ends_with(ending) {
                core_end = last - ending.len();
            }
        }
        let after = &piece[core_end..];
        Part { before: &piece[..first], key: letters(&piece[first..core_end]), after, ends_clause: after.chars().any(|c| ",.;:!?…)".contains(c)) }
    }
}

/// Letters and digits only, in lower case.
fn letters(text: &str) -> String {
    text.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

const VOWELS: &str = "aeiouy";

fn is_vowel(c: char) -> bool {
    VOWELS.contains(c)
}

/// Roughly how a word sounds, from its letters: spellings of the same sound are made the same
/// ("ph" and "f", "c" and "k" or "s", doubled letters). 'S' stands for the sound of "sh" and "ch".
fn sound(key: &str) -> Vec<char> {
    let c: Vec<char> = key.chars().collect();
    let mut out: Vec<char> = Vec::with_capacity(c.len());
    let at = |i: usize| c.get(i).copied().unwrap_or(' ');
    let mut i = 0;
    while i < c.len() {
        let (a, b, d) = (c[i], at(i + 1), at(i + 2));
        let (said, used): (&[char], usize) = match (a, b, d) {
            ('k', 'n', _) | ('g', 'n', _) if i == 0 => (&['n'], 2),
            ('w', 'r', _) if i == 0 => (&['r'], 2),
            ('p', 's', _) if i == 0 => (&['s'], 2),
            ('s', 'c', 'h') => (&['s', 'k'], 3),
            ('t', 'c', 'h') => (&['S'], 3),
            ('p', 'h', _) => (&['f'], 2),
            ('s', 'h', _) | ('c', 'h', _) => (&['S'], 2),
            ('t', 'h', _) => (&['t'], 2),
            ('g', 'h', _) => (&[], 2),
            ('c', 'k', _) => (&['k'], 2),
            ('q', 'u', _) => (&['k', 'w'], 2),
            ('d', 'g', _) => (&['j'], 2),
            ('w', 'h', _) => (&['w'], 2),
            ('c', 'e' | 'i' | 'y', _) => (&['s'], 1),
            ('g', 'e' | 'i' | 'y', _) => (&['j'], 1),
            ('c', _, _) | ('q', _, _) => (&['k'], 1),
            ('x', _, _) => (&['k', 's'], 1),
            ('z', _, _) => (&['s'], 1),
            _ => (&[], 0),
        };
        if used == 0 {
            out.push(a);
            i += 1;
        } else {
            out.extend_from_slice(said);
            i += used;
        }
    }
    // A letter written twice is one sound, and so are vowels written together ("ay", "ou").
    out.dedup_by(|next, kept| next == kept || (is_vowel(*next) && is_vowel(*kept)));
    out
}

/// Sounds that are easily taken for one another.
fn kin(a: char, b: char) -> bool {
    const GROUPS: [&str; 6] = ["bp", "dt", "gk", "fv", "sSj", "mn"];
    (is_vowel(a) && is_vowel(b)) || GROUPS.iter().any(|g| g.contains(a) && g.contains(b))
}

/// How alike two words sound, 0..1, or 0 when not alike enough to be the same word.
fn sounds_alike(heard: &[char], term: &[char]) -> f32 {
    let longest = heard.len().max(term.len());
    // Three sounds are too few to tell words apart by.
    if term.len() < 4 || heard.len().abs_diff(term.len()) * 4 > longest {
        return 0.0;
    }
    // Words that begin differently are different words.
    if heard[0] != term[0] && !kin(heard[0], term[0]) {
        return 0.0;
    }
    // Edit distance, in which swapping a sound for one of its kin, or an "h" more or less,
    // counts half.
    let gap = |c: char| if c == 'h' { 0.5 } else { 1.0 };
    let mut row: Vec<f32> = Vec::with_capacity(term.len() + 1);
    row.push(0.0);
    for t in term {
        row.push(row[row.len() - 1] + gap(*t));
    }
    for h in heard {
        let mut diagonal = row[0];
        row[0] += gap(*h);
        for (j, t) in term.iter().enumerate() {
            let swap = if h == t { 0.0 } else if kin(*h, *t) { 0.5 } else { 1.0 };
            let best = (diagonal + swap).min(row[j] + gap(*t)).min(row[j + 1] + gap(*h));
            diagonal = row[j + 1];
            row[j + 1] = best;
        }
    }
    let likeness = 1.0 - row[term.len()] / longest as f32;
    let needed = if term.len() <= 5 { 0.85 } else { 0.8 };
    if likeness >= needed {
        likeness
    } else {
        0.0
    }
}

/// Words so common that they are never taken for a misheard name.
fn is_ordinary(key: &str) -> bool {
    static WORDS: OnceLock<HashSet<&'static str>> = OnceLock::new();
    WORDS.get_or_init(|| ORDINARY.split_whitespace().collect()).contains(key)
}

const ORDINARY: &str = "a about above across actually add after again against ago agree all almost alone along already also although always am among an and another answer any anyone anything are area around as ask at away \
back bad base be because become been before began begin behind being believe below best better between big bit both bring build but buy by \
call came can cannot cant car care case change check clear close come coming company could couldnt country course cut \
data day days deal did didnt different do does doesnt doing done dont down during \
each early either else end enough even ever every everyone everything example \
face fact far feel few find fine first five for form found four free friday from front full \
gave get getting give given go goes going gone good got great group \
had half hand happen happy hard has hasnt have havent having he head hear heard hello help her here hes hey high him his hold home hope hour hours how however \
i idea if ill im important in into is isnt issue it its itself ive \
job just keep kind knew know known \
large last late later least leave left less let lets life like line list little live long look looking lot love low \
made main make making man many may maybe me mean means meet meeting might mind minute minutes miss monday money month months more morning most move much must my myself \
name near need needs never new next nice night no none not note nothing now number numbers \
of off often oh okay ok old on once one only open or other our out over own \
part people person place plan please point possible pretty probably problem project put \
question quite rather read ready real really reason remember right room run \
said same saturday saw say saying says second see seem seems seen send sent set several she should show side since small so some someone something soon sorry sort start started state still stop story such sunday sure \
take taken talk talking team tell ten test than thank thanks that thats the their them then there theres these they theyre thing things think this those though thought three through thursday time times to today together told tomorrow too took top toward try trying tuesday turn two \
under until up update us use used using usually \
very wait want wanted wants was wasnt way we wednesday week weeks well went were weve what whats when where whether which while who whole why will with within without wont word words work working world would wouldnt write wrong \
yeah year years yes yesterday yet you youll your youre yourself youve";

#[cfg(test)]
mod tests {
    use super::*;

    fn vocabulary(terms: &[&str]) -> Vocabulary {
        Vocabulary::new(&terms.iter().map(|t| t.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn misheard_names_are_put_right() {
        let v = vocabulary(&["Tacet", "Kubernetes", "Okonkwo", "GitHub", "Priya Raman", "Jira", "AWS"]);
        // Written differently, sounding the same.
        assert_eq!(v.correct("We use tacit for every call."), "We use Tacet for every call.");
        assert_eq!(v.correct("We tested Tays It with them."), "We tested Tacet with them.");
        assert_eq!(v.correct("It runs on Cooper Netties now."), "It runs on Kubernetes now.");
        assert_eq!(v.correct("Ask Mr. a con quo, please."), "Ask Mr. Okonkwo, please.");
        assert_eq!(v.correct("I asked Pria Ramon about it."), "I asked Priya Raman about it.");
        assert_eq!(v.correct("Put it in gira."), "Put it in Jira.");
        // The right letters in the wrong shape.
        assert_eq!(v.correct("Push it to git hub, then to aws."), "Push it to GitHub, then to AWS.");
        // What stands around a word stays: quotes, brackets, endings.
        assert_eq!(v.correct("(tacit's settings) and \"tasset\"?"), "(Tacet's settings) and \"Tacet\"?");
        // What is right already is left as it is.
        let right = "Tacet, Kubernetes and Priya Raman's GitHub.";
        assert_eq!(v.correct(right), right);
    }

    #[test]
    fn ordinary_speech_is_left_alone() {
        let v = vocabulary(&["Tacet", "Kubernetes", "Okonkwo", "GitHub", "Priya Raman", "Jira", "AWS", "Sam", "Annika", "Mira"]);
        for text in [
            "I need to set the date, and to test it first.",
            "That is one facet of the taste they had. We tasted it.",
            "The prior year was better. We prayed for rain, man.",
            "Good morning. I am happy to be here. I can send the updated numbers by Friday.",
            "The same thing happened: a con. Quote me on that.",
            "She was a nicer person than the mirror showed, and I cooperate with the committee.",
            "Give her a call, get up, and get hold of the gear.",
        ] {
            assert_eq!(v.correct(text), text);
        }
        // Nothing is joined across the end of a clause.
        assert_eq!(v.correct("He is a cooper. Netties are fish."), "He is a cooper. Netties are fish.");
        // And with no terms, or only unusable ones, nothing happens at all.
        assert_eq!(vocabulary(&[]).correct("tacit"), "tacit");
        assert!(vocabulary(&["", "  ", "...", "one two three four five"]).is_empty());
        assert_eq!(vocabulary(&["Tacet", "tacet", " TACET "]).len(), 1);
    }

    #[test]
    fn the_words_and_their_times_are_put_right_too() {
        let v = vocabulary(&["Kubernetes"]);
        let word = |text: &str, start: f64, end: f64| Word { text: text.to_string(), start, end };
        let mut heard = Recognition {
            text: "It runs on Cooper Netties, mostly.".to_string(),
            words: vec![word("It", 0.0, 0.2), word("runs", 0.2, 0.5), word("on", 0.5, 0.6), word("Cooper", 0.7, 1.0), word("Netties,", 1.0, 1.4), word("mostly.", 1.5, 2.0)],
            ..Default::default()
        };
        v.apply(&mut heard);
        assert_eq!(heard.text, "It runs on Kubernetes, mostly.");
        assert_eq!(heard.words.len(), 5);
        assert_eq!(heard.words[3], word("Kubernetes,", 0.7, 1.4));
        assert_eq!(heard.words[4], word("mostly.", 1.5, 2.0));
    }

    #[test]
    fn sounds_are_compared_not_letters() {
        let s = |w: &str| sound(&letters(w)).into_iter().collect::<String>();
        assert_eq!(s("Tacet"), s("tasset"));
        assert_eq!(s("Phil"), s("fill"));
        assert_eq!(s("Jira"), s("gira"));
        assert_eq!(s("knight"), "nit");
        assert_eq!(s("quick"), "kwik");
        assert!(sounds_alike(&sound("tacit"), &sound("tacet")) > 0.85);
        assert_eq!(sounds_alike(&sound("facet"), &sound("tacet")), 0.0, "they begin differently");
        assert_eq!(sounds_alike(&sound("test"), &sound("tacet")), 0.0);
        assert_eq!(sounds_alike(&sound("sam"), &sound("sam")), 0.0, "too short to go by sound");
    }
}
