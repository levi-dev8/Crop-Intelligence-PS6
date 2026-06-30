def recommend_irrigation(crop, stress):

    if crop=="Wheat":

        if stress=="High":

            return "Apply 20 mm irrigation within 24 hours."

        elif stress=="Moderate":

            return "Apply 10 mm irrigation within 48 hours."

        else:

            return "No irrigation required."

    elif crop=="Barley":

        if stress=="High":

            return "Apply 15 mm irrigation."

        elif stress=="Moderate":

            return "Monitor for 2 days."

        else:

            return "No irrigation."

    elif crop=="Rapeseed":

        if stress=="High":

            return "Apply 18 mm irrigation."

        elif stress=="Moderate":

            return "Irrigate tomorrow."

        else:

            return "No irrigation."

    return "Unknown crop."