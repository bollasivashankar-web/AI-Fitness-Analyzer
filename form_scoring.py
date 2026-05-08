def squat_form_score(knee_angle, back_angle):
    score = 100

    # Ideal squat knee angle ~90
    score -= abs(knee_angle - 90) * 0.5

    # Back should be upright (~160)
    score -= abs(back_angle - 160) * 0.3

    return max(0, round(score, 2))
