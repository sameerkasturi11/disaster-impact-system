BASE_GUIDANCE = {
    "High": {
        "risk": "HIGH",
        "message": "Life-threatening conditions detected.",
        "action": "Execute emergency plan immediately.",
        "steps": [
            "Trigger family emergency communication plan",
            "Gather emergency go-bags and critical documents",
            "Coordinate with local authorities and neighbors"
        ]
    },
    "Medium": {
        "risk": "MEDIUM",
        "message": "Significant disruption possible.",
        "action": "Prepare to act quickly if conditions worsen.",
        "steps": [
            "Charge phones and power banks",
            "Reinforce doors, windows, and loose items",
            "Review evacuation routes and assembly points"
        ]
    },
    "Low": {
        "risk": "LOW",
        "message": "Minimal immediate impact expected.",
        "action": "Maintain awareness and support readiness efforts.",
        "steps": [
            "Share status with family or response teams",
            "Verify emergency kits and medical supplies",
            "Track official advisories for changes"
        ]
    }
}


PROXIMITY_LABELS = {
    "in_zone": "Inside affected location",
    "nearby": "Near impact radius",
    "monitoring": "Outside impact radius"
}


PROXIMITY_ADJUSTMENTS = {
    "in_zone": {
        "High": {
            "message": " You are inside the impact zone.",
            "action": "Evacuate now or reach pre-identified safe shelter.",
            "steps": [
                "Move to high ground or reinforced structure immediately",
                "Assist children, elderly, and persons with disabilities first",
                "Turn off electricity, gas, and water if safe to do so",
                "Carry only essential items and identification"
            ]
        },
        "Medium": {
            "message": " Impacts are approaching your location.",
            "action": "Pack essentials and be ready to relocate within minutes.",
            "steps": [
                "Keep vehicles fueled and ready",
                "Secure pets and livestock",
                "Coordinate with neighbors for mutual assistance"
            ]
        },
        "Low": {
            "message": " Situation is calm but can change quickly.",
            "action": "Stay indoors and monitor updates every 30 minutes.",
            "steps": [
                "Keep emergency alerts audible",
                "Limit movement to essential needs only"
            ]
        }
    },
    "nearby": {
        "High": {
            "message": " Severe impact reported close to you.",
            "action": "Prepare to shelter displaced persons and stay evacuation-ready.",
            "steps": [
                "Pre-stage supplies for 72 hours",
                "Identify and clear routes to shelters",
                "Assist authorities with rapid alerts to neighbors"
            ]
        },
        "Medium": {
            "message": " Emergency conditions may expand to your area.",
            "action": "Review contingency plans and stay on standby.",
            "steps": [
                "Share verified updates with community groups",
                "Check on vulnerable neighbors",
                "Suspend non-essential travel"
            ]
        },
        "Low": {
            "message": " You are currently outside the danger perimeter.",
            "action": "Support preparedness activities and stay informed.",
            "steps": [
                "Offer assistance to first responders if trained",
                "Ensure transport and shelter options remain available"
            ]
        }
    },
    "monitoring": {
        "High": {
            "message": " High-impact event confirmed elsewhere.",
            "action": "Coordinate remote support and logistics for affected zones.",
            "steps": [
                "Share verified information through social channels",
                "Assist with donation drives or resource mobilization",
                "Maintain contact with families inside the disaster zone"
            ]
        },
        "Medium": {
            "message": " Moderate impact detected, monitoring required.",
            "action": "Prepare to deploy support teams or resources if requested.",
            "steps": [
                "Track official bulletins every hour",
                "Document needs from affected contacts",
                "Review volunteer rosters and logistics"
            ]
        },
        "Low": {
            "message": " Low risk currently. Maintain watch status.",
            "action": "Amplify public awareness and readiness messaging.",
            "steps": [
                "Conduct quick readiness drills",
                "Verify supply chains for relief materials"
            ]
        }
    }
}


def get_action(severity: str, proximity: str = "in_zone"):
    """Return expert guidance based on severity classification and user proximity."""

    severity_key = severity.capitalize()
    if severity_key not in BASE_GUIDANCE:
        raise ValueError(f"Unsupported severity level: {severity}")

    if proximity not in PROXIMITY_ADJUSTMENTS:
        raise ValueError(f"Unsupported proximity level: {proximity}")

    guidance = BASE_GUIDANCE[severity_key].copy()
    overlay = PROXIMITY_ADJUSTMENTS[proximity][severity_key]

    guidance["message"] = (guidance["message"] + overlay.get("message", "")).strip()
    guidance["action"] = overlay.get("action", guidance["action"])
    guidance["steps"] = guidance["steps"] + overlay.get("steps", [])
    guidance["proximity"] = PROXIMITY_LABELS[proximity]

    return guidance
