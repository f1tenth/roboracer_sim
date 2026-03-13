FROM ubuntu:24.04

ARG DEBIAN_FRONTEND="noninteractive"

# apt packages
RUN apt-get update --fix-missing && \
    apt-get install -y software-properties-common && \
    apt-get update && \
    apt-get install -y \
    git \
    vim \
    tmux \
    automake \
    ffmpeg \
    build-essential \
    htop \
    curl \
    libglvnd0 \
    libegl1 \
    && rm -rf /var/lib/apt/lists/*

ENV WORKPATH=/root/stl_team_game/
RUN mkdir -p $WORKPATH

# UV installer
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"
# python 3.13
RUN uv python install 3.13

# git keys
RUN git config --global gpg.format ssh
RUN git config --global user.signingkey /root/.ssh/id_ed25519.pub

ADD . $WORKPATH
WORKDIR $WORKPATH

RUN uv sync

ENTRYPOINT ["/bin/bash"]