import kagglehub
from kagglehub import KaggleDatasetAdapter
import sqlite3
import pandas as pd
import os

# Target Subreddits (Expanded for 100k active users)
# Mix of TV, Movies, Anime, Gaming, and Books (Fandoms)
FANDOM_SUBREDDITS = [
    # TV (Previous)
    'gameofthrones', 'asoiaf', 'breakingbad', 'bettercallsaul', 
    'thewalkingdead', 'madmen', 'sherlock', 'doctorwho', 
    'arrow', 'TheFlash', 'Shield', 'Daredevil', 'Defenders',
    'community', 'ParksandRec', 'DunderMifflin', 'ModernFamily', 
    'bigbangtheory', 'television', 'HouseOfCards', 'OrangeIsTheNewBlack',
    'SiliconValleyHBO', 'TrueDetective', 'fargo', 'HannibalTV',
    'supernatural', 'lost', 'buffy', 'firefly', 'xfiles', 'twinpeaks',
    'arresteddevelopment', 'seinfeld', 'howimetyourmother', 'friends',
    'southpark', 'futurama', 'simpsons', 'familyguy', 'archer', 
    'rickandmorty', 'adventuretime', 'mylittlepony', 'thelastairbender',
    'rupaulsdragrace', 'topgear',
    
    # Movies / Franchises
    'movies', 'starwars', 'harrypotter', 'marvelstudios', 'DC_Cinematic',
    'comicbooks', 'batman', 'superman', 'avengers', 'lotr', 'tolkienfans',
    'hungergames', 'startrek',
    
    # Anime / Manga
    'anime', 'manga', 'onepiece', 'naruto', 'bleach', 'fairytail', 
    'dragonball', 'attackontitan', 'fullmetalalchemist', 'pokemon',
    
    # Gaming (Huge communities, strong personas)
    'gaming', 'leagueoflegends', 'dota2', 'starcraft', 'hearthstone',
    'csgo', 'overwatch', 'minecraft', 'wow', 'runescape', 'destinythegame',
    'skyrim', 'fallout', 'masseffect', 'witcher', 'darksouls', 'zelda',
    'smashbros', 'nintendo', 'ps4', 'xboxone', 'pcmasterrace',
    'grandtheftauto', 'halo', 'callofduty', 'battlefield',
    
    # Books / General Geek
    'books', 'fantasy', 'scifi', 'writing', 'boardgames', 'dnd', 'magicTCG'
]

# Create SQL tuple string
ph = "', '".join(FANDOM_SUBREDDITS)
sql_filter = f"subreddit IN ('{ph}')"

print("Accessing Dataset...")
# File is already cached from previous run
file_path = "database.sqlite"

try:
    query = f"SELECT * FROM May2015 WHERE {sql_filter}"
    print(f"Executing Query for {len(FANDOM_SUBREDDITS)} subreddits...")
    
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "kaggle/reddit-comments-may-2015",
        file_path,
        sql_query=query
    )
    
    print(f"Success! Fetched {len(df)} rows.")
    
    output_file = "fandom_may2015.csv"
    print(f"Saving to {output_file}...")
    df.to_csv(output_file, index=False)
    print("Done.")

except Exception as e:
    print(f"Error: {e}")
