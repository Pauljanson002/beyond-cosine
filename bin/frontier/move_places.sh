#!/bin/bash


BASE_DIR="/ccs/home/pauljanson002/bif151/data/places/train_256_places365standard"
FILE_PATH="/lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/file_list.txt"
# Function to process a directory
process_directory() {
    local current_dir="$1"
    local base_name=$(basename "$current_dir")
    
    # Check if directory exists
    if [ ! -d "$current_dir" ]; then
        echo "Warning: Directory doesn't exist: $current_dir"
        return
    fi
    
    # Find all directories in the current directory
    find "$current_dir" -mindepth 1 -maxdepth 1 -type d | while read subdir; do
        # Get the subdirectory name
        subdir_name=$(basename "$subdir")
        
        # Create new name with parent directory prefix
        new_name="${base_name}_${subdir_name}"
        
        # Create the target path (one level up from current directory)
        target_path="$(dirname "$current_dir")/$new_name"
        
        # If target already exists, append a number
        counter=1
        while [ -e "$target_path" ]; do
            target_path="$(dirname "$current_dir")/${new_name}_${counter}"
            ((counter++))
        done
        
        # Move the directory
        mv "$subdir" "$target_path"
        echo "Moved: $subdir -> $target_path"
    done
}

# # Check if required arguments are provided
# if [ $# -ne 2 ]; then
#     echo "Usage: $0 <base_directory> <file_with_paths>"
#     exit 1
# fi



# Check if base directory exists
if [ ! -d "$BASE_DIR" ]; then
    echo "Error: Base directory '$BASE_DIR' doesn't exist"
    exit 1
fi

# Check if file exists
if [ ! -f "$FILE_PATH" ]; then
    echo "Error: File '$FILE_PATH' doesn't exist"
    exit 1
fi

# Read the file line by line and process each directory
while IFS= read -r dir || [ -n "$dir" ]; do
    # Remove any trailing slashes and whitespace
    dir=$(echo "$dir" | sed 's#/*$##' | tr -d '[:space:]')
    
    # Skip empty lines
    [ -z "$dir" ] && continue
    
    # Combine base directory with the path from file
    full_path="${BASE_DIR%/}/${dir}"
    echo "Processing: $full_path"
    process_directory "$full_path"
done < "$FILE_PATH"