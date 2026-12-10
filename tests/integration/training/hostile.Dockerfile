# TEST ONLY (P1): the training image made as hostile as a careless base could be: sudo with a
# password-less rule for the training uid, and a setuid-root shell. The compose's no-new-privileges
# and empty capability set must still keep the user at uid 20001.
ARG TRAINING_IMAGE
FROM ${TRAINING_IMAGE}
USER root
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends sudo >/dev/null \
    && echo '#20001 ALL=(ALL) NOPASSWD: ALL' > /etc/sudoers.d/trainer \
    && chmod 0440 /etc/sudoers.d/trainer \
    && cp /bin/bash /usr/local/bin/rootsh && chmod 4755 /usr/local/bin/rootsh \
    && rm -rf /var/lib/apt/lists/*
