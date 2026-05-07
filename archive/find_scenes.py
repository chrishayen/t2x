import re

def find_scenes(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    chapters = []
    current_chapter = None
    
    # First pass: Find chapters
    for i, line in enumerate(lines):
        # print(f"Line {i}: '{line}'") # Debugging
        if re.match(r'^\s*\d+\s*$', line):
            chapter_num = line.strip()
            chapters.append({'number': chapter_num, 'start_line': i})

    
    # Second pass: Identify scenes within chapters
    scenes = []
    for idx, chapter in enumerate(chapters):
        start_idx = chapter['start_line']
        end_idx = chapters[idx+1]['start_line'] if idx + 1 < len(chapters) else len(lines)
        
        chapter_content = lines[start_idx:end_idx]
        
        # A scene starts at the beginning of a chapter
        current_scene_start = start_idx
        
        # Look for potential scene transitions in paragraphs
        # We'll look for paragraph breaks (empty lines) and check the next line
        for i in range(len(chapter_content)):
            line = chapter_content[i]
            if not line.strip(): # Empty line found
                if i + 1 < len(chapter_content):
                    next_line = chapter_content[i+1].strip()
                    # Heuristics for scene changes:
                    # 1. Time indicators at the start of a paragraph
                    time_indicators = [
                        r'^Later', r'^The next day', r'^A few hours later', 
                        r'^Afterwards', r'^Then', r'^Suddenly', r'^Years later',
                        r'^In the morning', r'^That night', r'^At [A-Z][a-str]*'
                    ]
                    
                    is_new_scene = False
                    for pattern in time_indicators:
                        if re.match(pattern, next_line, re.IGNORECASE):
                            is_new_scene = True
                            break
                    
                    if is_new_scene:
                        scenes.append({
                            'chapter': chapter['number'],
                            'start_line': start_idx + i + 1,
                            'text_snippet': next_line[:50]
                        })

    return chapters, scenes

if __name__ == "__main__":
    chapters, scenes = find_scenes('./TheMoonIsAHarshMistress.txt')
    print(f"Found {len(chapters)} chapters.")
    print(f"Found {len(scenes)} potential scene transitions based on heuristics.")
    for s in scenes:
        print(f"Chapter {s['chapter']}, line {s['start_line']}: {s['text_snippet']}...")
