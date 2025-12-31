import os

image_files = []
os.chdir(os.path.join("data", "PLastic_AI"))
for filename in os.listdir(os.getcwd()):
    if filename.endswith(".jpg"):
        #Store paths relative to training data root for Darknet
        image_files.append("data/obj/" + filename)
os.chdir("..")
with open("train.txt", "w") as outfile:
    for image in image_files:
        outfile.write(image)
        outfile.write("\n")
    outfile.close()
os.chdir("..")
