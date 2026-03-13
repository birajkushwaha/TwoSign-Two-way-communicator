import time

class TextBuffer:
    def __init__(self, repeat_delay=1.5):
        self.confirmed_sentence = "" # Words finalized with SPACE or Selection
        self.draft_word = ""          # Current characters being signed
        
        self.last_letter = None
        self.last_time = 0.0
        self.repeat_delay = repeat_delay

    def push(self, letter):
        """Adds a letter to the current draft word with debounce."""
        if letter is None: return

        now = time.time()
        # Debounce: Prevent same letter from repeating too fast
        if letter == self.last_letter and (now - self.last_time) < self.repeat_delay:
            return

        self.draft_word += letter
        self.last_letter = letter
        self.last_time = now

    def backspace(self):
        """Deletes last char from draft, or last char from sentence if draft is empty."""
        if len(self.draft_word) > 0:
            self.draft_word = self.draft_word[:-1]
        elif len(self.confirmed_sentence) > 0:
            self.confirmed_sentence = self.confirmed_sentence[:-1]
        
        self.last_letter = None # Reset repeat protection on delete

    def commit_word(self, finalized_word):
        """Moves a word to the confirmed sentence and adds a space."""
        self.confirmed_sentence += finalized_word.upper() + " "
        self.draft_word = ""
        self.last_letter = None

    def space(self):
        """Regular space if not using auto-complete logic."""
        if self.draft_word:
            self.confirmed_sentence += self.draft_word + " "
            self.draft_word = ""
        elif not self.confirmed_sentence.endswith(" "):
            self.confirmed_sentence += " "
        self.last_letter = None

    def clear(self):
        self.confirmed_sentence = ""
        self.draft_word = ""
        self.last_letter = None

    def get_full_text(self):
        return self.confirmed_sentence + self.draft_word

    def get_draft(self):
        return self.draft_word