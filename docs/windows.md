# Using Lexer Studio on Windows

## Open a hosted Studio

### Connect through SSH

The current VPS setup uses an SSH tunnel. Ask your administrator for the SSH hostname, your username, and any key setup instructions. Anyone with access to this Studio instance works in the same Lexer Studio organization. [VPS deployment guide](deploy.md#7-studio)

1. Open PowerShell. If `Get-Command ssh` fails, enable **OpenSSH Client** in Windows Optional Features. [Microsoft OpenSSH guide](https://learn.microsoft.com/en-us/windows/terminal/tutorials/ssh)
2. Replace `your-user@your-vps-host` with your SSH username and hostname, then run the command below. Keep PowerShell open while you use Studio.

   ```powershell
   ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:3000:127.0.0.1:3000 your-user@your-vps-host
   ```

3. Open [http://localhost:3000](http://localhost:3000) in Edge or Chrome.

If port `3000` is already in use on your PC, change the first `3000` in the command to `3001` and open [http://localhost:3001](http://localhost:3001). Press `Ctrl+C` in PowerShell when you finish to close the tunnel.

## Run your own copy with WSL2

Use Ubuntu through Windows Subsystem for Linux 2 (WSL2) to run the API, worker, database, and Studio on your PC.

1. Open PowerShell as administrator and install Ubuntu. Restart Windows if prompted, then open **Ubuntu** from the Start menu and finish creating your Linux account. Use `wsl -l -v` in PowerShell to confirm Ubuntu shows version `2`. [Microsoft WSL installation guide](https://learn.microsoft.com/en-us/windows/wsl/install)

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

2. In Ubuntu, install the prerequisites from step 3 of the [README's Windows setup](../README.md#windows-wsl2). Then clone the Lexer Studio repository inside your Ubuntu home directory at `~/docintel`. Keep the checkout and its local data on Ubuntu's filesystem so the worker can use Linux file locks.
3. In Ubuntu, follow the README to [start Postgres](../README.md#2-database), [initialize the backend and start the API and worker](../README.md#3-backend), and [configure and start Studio](../README.md#4-studio-web). Copy the `dik_…` key from the backend setup into `web/.env.local` as `LEXER_STUDIO_API_KEY`. The API URL for this setup is `http://127.0.0.1:8000`.
4. Keep the API, worker, and Studio terminals running. Open [http://localhost:3000](http://localhost:3000) in your Windows browser. [Microsoft WSL networking guide](https://learn.microsoft.com/en-us/windows/wsl/networking#accessing-linux-networking-apps-from-windows-localhost)

Basic parsing runs on your CPU. Search and answers require the separate model server. [Model server setup](model-server.md)

If you use **Docker Desktop** instead, enable its WSL2 backend and use Linux containers. The current Compose setup expects RunPod configuration and SSH files on the machine running Compose. [Docker Desktop setup](https://docs.docker.com/desktop/features/wsl/) · [Compose configuration](deploy.md#5-configure-and-start-on-the-host-in-docintel) · [RunPod setup](deploy.md#8-retrieval-and-answers)