import os

image_files = []
os.chdir(os.path.join("data", "Validation"))
for filename in os.listdir(os.getcwd()):
    if filename.endswith(".jpg"):
        #Store validation images with Darknet-friendly relative paths
        image_files.append("data/test/" + filename)
os.chdir("..")
with open("test.txt", "w") as outfile:
    for image in image_files:
        outfile.write(image)
        outfile.write("\n")
    outfile.close()
os.chdir("..")
