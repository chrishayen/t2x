import re

def identify_scenes(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    chapters = []
    current_chapter_start = 0
    
    # First pass: find chapter starts
    for i, line in enumerate(lines):
        if re.match(r'^[[:space:]]*[0-9]+[[:space:]]*$', line):
            if i > current_chapter_start:
                chapters.append((current_chapter_start, i))
            current_chapter_start = i

    chapters.append((current_chapter_start, len(lines)))

    scenes = []

    # Second pass: find scenes within chapters
    for start, end in chapters:
        chapter_text = "".join(lines[start:end])
        chapter_num = lines[start].strip()
        if not chapter_num:
            continue
            
        print(f"Analyzing Chapter {chapter_num}...")
        
        # Heuristic for scene changes: 
        # Look for sentences that start with "I was in", "I went to", "I took", etc.
        # or lines that seem to introduce a new location.
        
        # We'll split the chapter into sentences (roughly)
        sentences = re.split(r'(?<=[.!?])\s+', chapter_text)
        
        current_scene_location = "Unknown"
        chapter_scenes = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check for location indicators
            match = re.search(r'(I was in|I went to|I took|I arrived at|I entered|We moved to|I came up from)\s+([^.,!?;]+)', sentence, re.IGNORECASE)
            if match:
                new_location = match.group(2).strip()
                # Clean up the location (remove trailing words if it's too long)
                if len(new_location) > 50:
                    new_location = new_location[:47] + "..."
                
                if new_location != current_scene_location:
                    current_scene_location = new_location
                    chapter_scenes.append((current_scene_location, sentence))
                else:
                    # Still in the same scene but maybe a new detail? 
                    # For screenplay purposes, we only care about location changes.
                    pass
            else:
                # If no explicit indicator, it's part of the current scene
                pass

        if not chapter_scenes:
            # If no scenes found by heuristic, just call the whole chapter one scene
            chapter_scenes = [("Unknown Location", "Start of Chapter")]
            
        for loc, desc in chapter_scenes:
            scenes.append((chapter_num, loc, desc))

    return scenes

if __name__ == "__main__":
    file_path = './TheMoonIsAHarshMistress.txt'
    try:
        all_scenes = identify_scenes(file_path)
        print("\n--- Identified Scenes ---")
        for ch, loc, desc in all_scenes:
            print(f"Chapter {ch} | Location: {loc} | Scene Start: {desc[:100]}...")
    except Exception as e:
        print(f"Error: {e}")
