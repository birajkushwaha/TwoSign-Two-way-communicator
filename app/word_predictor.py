class WordPredictor:
    def __init__(self, dictionary=None):
        """
        WordPredictor with 200+ word dictionary, idle suggestions, no fuzzy matching.
        """
        if dictionary is None:
            self.dictionary = [
                # Greetings & Phrases
                "HELLO", "HI", "HEY", "GOODBYE", "BYE", "PLEASE", "THANK", "THANKS",
                "WELCOME", "SORRY", "EXCUSE", "YES", "NO", "OK", "OKAY", "FINE",
                "GOOD", "GREAT", "NICE", "SURE", "AGAIN", "PLEASE", "READY", "PLEASE",

                # Pronouns
                "I", "ME", "MY", "MINE", "YOU", "YOUR", "YOURS",
                "HE", "HIM", "HIS", "SHE", "HER", "HERS",
                "IT", "ITS", "WE", "US", "OUR", "OURS",
                "THEY", "THEM", "THEIR", "THEIRS", "WHO", "WHAT", "THIS", "THAT",
                "THESE", "THOSE",

                # Articles & Conjunctions
                "A", "AN", "THE", "AND", "OR", "BUT", "IF", "SO", "BECAUSE",
                "THEN", "THAN", "ALSO", "TOO", "NOT", "VERY", "JUST", "STILL",

                # Common Verbs
                "AM", "IS", "ARE", "WAS", "WERE", "BE", "BEEN",
                "DO", "DID", "DOES", "DONE", "HAVE", "HAS", "HAD",
                "CAN", "WILL", "WOULD", "SHOULD", "COULD", "MAY", "MIGHT",
                "GO", "WENT", "GONE", "COME", "CAME", "GET", "GOT", "GIVE", "GAVE",
                "TAKE", "TOOK", "MAKE", "MADE", "KNOW", "KNEW", "THINK", "THOUGHT",
                "SEE", "SAW", "LOOK", "WANT", "NEED", "FEEL", "FELT",
                "USE", "FIND", "FOUND", "TELL", "TOLD", "WORK", "WORKED",
                "CALL", "TRY", "TRIED", "ASK", "ASKED", "HELP", "HELPED",
                "PLAY", "EAT", "ATE", "DRINK", "DRANK", "SLEEP", "SLEPT",
                "READ", "WRITE", "WROTE", "SIGN", "TALK", "TALKED",
                "STOP", "START", "KEEP", "BUY", "BOUGHT", "PAY", "PAID",
                "WAIT", "LEARN", "MEET", "MET", "DRIVE", "DROVE",
                "WALK", "WALKED", "RUN", "RAN", "STAND", "SAT", "WATCH", "WATCHED",
                "LIVE", "LOVE", "LIKE", "HATE", "HOPE", "WISH", "TRY", "SHOW",
                "OPEN", "CLOSE", "PUT", "BRING", "BROUGHT", "LEAVE", "LEFT",

                # Questions
                "WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHICH", "WHO",

                # Feelings & States
                "HAPPY", "SAD", "ANGRY", "TIRED", "SLEEPY", "HUNGRY", "THIRSTY",
                "SICK", "HURT", "PAIN", "BAD", "BETTER", "BEST", "WORST",
                "COLD", "HOT", "WARM", "BIG", "SMALL", "FAST", "SLOW",
                "NEW", "OLD", "SCARED", "SURPRISED", "BORED", "BUSY", "PROUD",
                "WORRIED", "EXCITED", "CONFUSED", "LOST", "SAFE", "WELL",

                # People & Family
                "NAME", "FRIEND", "FAMILY", "MOTHER", "FATHER", "MOM", "DAD",
                "BROTHER", "SISTER", "SON", "DAUGHTER", "BABY", "CHILD", "CHILDREN",
                "DOCTOR", "POLICE", "TEACHER", "STUDENT", "MAN", "WOMAN",
                "BOY", "GIRL", "BOSS", "PEOPLE", "PERSON", "EVERYONE", "SOMEONE",

                # Places
                "HOME", "HOUSE", "SCHOOL", "WORK", "OFFICE", "HOSPITAL", "STORE",
                "ROOM", "BED", "TABLE", "CHAIR", "RESTAURANT", "PARK", "BANK",
                "CITY", "TOWN", "COUNTRY", "STREET", "BATHROOM", "KITCHEN",
                "AIRPORT", "STATION", "MARKET", "HOTEL", "CHURCH", "LIBRARY",
                "GYM", "SHOP", "MALL", "ROAD", "OUTSIDE", "INSIDE",

                # Things & Objects
                "BOOK", "PHONE", "MONEY", "WATER", "FOOD", "BREAD", "COFFEE",
                "TEA", "CAR", "BIKE", "BUS", "TRAIN", "PAPER", "PEN", "PENCIL",
                "COMPUTER", "LAPTOP", "TV", "MOVIE", "MUSIC", "CLOTHES", "SHIRT",
                "SHOES", "BAG", "BOX", "DOOR", "WINDOW", "KEY", "MEDICINE", "BILL",
                "CARD", "TICKET", "PHOTO", "PICTURE", "LETTER", "GLASS", "BOTTLE",

                # Time
                "TIME", "DAY", "NIGHT", "MORNING", "EVENING", "AFTERNOON",
                "TODAY", "TOMORROW", "YESTERDAY", "NOW", "LATER", "SOON",
                "WEEK", "MONTH", "YEAR", "HOUR", "MINUTE", "ALWAYS", "NEVER",
                "SOMETIMES", "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY",
                "FRIDAY", "SATURDAY", "SUNDAY",

                # Numbers & Quantity
                "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT",
                "NINE", "TEN", "FIRST", "SECOND", "MANY", "MUCH", "SOME",
                "FEW", "ALL", "NONE", "BOTH", "EVERY", "EACH", "LAST", "NEXT",
                "MORE", "LESS", "ENOUGH", "ONLY",

                # Colors
                "RED", "BLUE", "GREEN", "YELLOW", "BLACK", "WHITE",
                "GRAY", "ORANGE", "PURPLE", "PINK", "BROWN",

                # Health & Emergency
                "HELP", "EMERGENCY", "AMBULANCE", "FIRE", "DANGER",
                "BLOOD", "DIZZY", "BREATHE", "HOSPITAL", "ALLERGY",
            ]
        else:
            self.dictionary = [w.upper() for w in dictionary]

        self.dictionary = sorted(list(set(self.dictionary)))

        # Words to show when user is idle / hasn't started signing
        self.idle_suggestions = ["I", "HELLO", "WHAT", "YES", "NO"]

    def get_suggestions(self, current_word):
        """
        Returns suggestions based on prefix matching, falling back to fuzzy matching.
        Shows idle starter words when current_word is empty.
        """
        if not current_word:
            return self.idle_suggestions

        current_word = current_word.upper()

        # 1. First, try prefix matching (high precision)
        prefix_matches = [word for word in self.dictionary if word.startswith(current_word)]
        prefix_matches.sort(key=lambda x: (len(x), x))

        # 2. If few prefix matches, add fuzzy matches (to catch typos/mis-signs)
        import difflib
        fuzzy_matches = difflib.get_close_matches(current_word, self.dictionary, n=5, cutoff=0.5)
        
        # Combine and deduplicate while preserving order
        combined = []
        seen = set()
        for word in prefix_matches + fuzzy_matches:
            if word not in seen:
                combined.append(word)
                seen.add(word)

        # Sort: exact match first
        combined.sort(key=lambda x: (x != current_word))

        return combined[:5]

    def apply_suggestion(self, current_text, suggestion):
        """Replaces the current last word with the selected suggestion."""
        tokens = current_text.split(" ")
        if not tokens:
            return suggestion + " "
        tokens[-1] = suggestion.upper()
        return " ".join(tokens) + " "

    def is_valid_word(self, word):
        """Returns True if the word exists in the dictionary."""
        return word.upper() in self.dictionary

    def get_best_autocorrect(self, word):
        """Returns the single best prefix match for a word."""
        suggestions = self.get_suggestions(word)
        return suggestions[0] if suggestions else None